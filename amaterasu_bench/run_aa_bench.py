import argparse
import html
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
USERDATA_DIR = PROJECT_ROOT / "workspace" / "userdata" / "bench_reports"
OUT_DIR = USERDATA_DIR if USERDATA_DIR.exists() else (BASE_DIR / "reports")
AA_DIR = OUT_DIR / "aa_compat"

FILLER = (
    "Modern GPU inference engines for hybrid linear-attention and grouped-query attention "
    "models balance memory bandwidth utilization during small-batch autoregressive decoding "
    "against compute throughput during long-context prefill. Speculative decoding amortizes "
    "weight reads by verifying candidate tokens in parallel with exact rejection sampling. "
)

def try_o200k(text: str) -> Optional[int]:
    try:
        import tiktoken  # type: ignore
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:
        return None

def make_tier_prompt(target_tokens: int, seed_idx: int) -> str:
    reps = max(1, int((target_tokens - 80) / 72))
    body = "".join(f"[Sec {i}] {FILLER}\n" for i in range(reps))
    return (
        f"[AA-Perf-Probe run={seed_idx} target_isl={target_tokens}]\n{body}\n"
        "Summarize in ~250 words: (1) why M=1 is bandwidth-bound, "
        "(2) how speculative verification speeds it up, and (3) why state rollback matters."
    )

def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = (len(s) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] if lo == hi else s[lo] * (hi - i) + s[hi] * (i - lo)

def stream_req(base_url: str, model: str, prompt: str, max_tokens: int = 384, api_key: str = "EMPTY", timeout_s: int = 900, reasoning_effort: str = "") -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=({"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"} if (api_key and api_key != "EMPTY") else {"Content-Type": "application/json"}),
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok = None
    first_ans = None
    r_parts: List[str] = []
    a_parts: List[str] = []
    usage: dict = {}
    in_think = False
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            try:
                obj = json.loads(ds)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            rc = d.get("reasoning_content") or d.get("reasoning") or ""
            ct = d.get("content") or ""
            now = time.perf_counter()
            if rc:
                chunks += 1
                if first_tok is None:
                    first_tok = now
                r_parts.append(rc)
            if ct:
                chunks += 1
                if first_tok is None:
                    first_tok = now
                seg = ct
                if "<think>" in seg:
                    in_think = True
                    seg = seg.split("<think>", 1)[1]
                if in_think:
                    if "</think>" in seg:
                        rp, ap = seg.split("</think>", 1)
                        r_parts.append(rp)
                        in_think = False
                        if ap:
                            if first_ans is None and ap.strip():
                                first_ans = now
                            a_parts.append(ap)
                    else:
                        r_parts.append(seg)
                else:
                    if first_ans is None and seg.strip():
                        first_ans = now
                    a_parts.append(seg)

    t1 = time.perf_counter()
    r_txt, a_txt = "".join(r_parts), "".join(a_parts)
    ttft = (first_tok - t0) if first_tok is not None else (t1 - t0)
    ttfat = (first_ans - t0) if first_ans is not None else (t1 - t0)
    e2e = max(1e-6, t1 - t0)
    gen = max(1e-6, e2e - ttft)
    in_tok = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
    out_tok = int(usage.get("completion_tokens") or max(1, chunks))
    o200 = try_o200k(r_txt + a_txt)
    return {
        "reasoning": r_txt,
        "answer": a_txt,
        "prompt_tokens": in_tok,
        "output_tokens": out_tok,
        "ttft_s": ttft,
        "ttfat_s": ttfat,
        "e2e_s": e2e,
        "tok_s": out_tok / gen,
        "tok_s_o200k": (o200 / gen) if o200 else None,
    }

def grade_item(task: dict, ans: str) -> Tuple[float, str]:
    g = task["grader"]
    if g == "json_kv":
        m = re.search(r"\{.*\}", ans, re.DOTALL)
        if not m:
            return 0.0, "JSON missing"
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return 0.0, "JSON parse fail"
        exp = task["expect"]
        hits = 0
        for k, v in exp.items():
            got = obj.get(k)
            if isinstance(v, (int, float)) and isinstance(got, (int, float)):
                hits += int(abs(float(got) - float(v)) <= 1e-2)
            elif isinstance(v, str) and isinstance(got, str):
                hits += int(got.strip().lower() == v.strip().lower())
            else:
                hits += int(got == v)
        return (1.0 if hits == len(exp) else round(hits / len(exp), 2)), f"{hits}/{len(exp)} keys"
    if g == "number":
        m = re.search(r"FINAL\s*[:=]\s*([-+]?\d[\d,]*(?:\.\d+)?)", ans, re.IGNORECASE)
        val_s = m.group(1) if m else (re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", ans)[-1] if re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", ans) else None)
        if not val_s:
            return 0.0, "no number"
        got, exp, tol = float(val_s.replace(",", "")), float(task["expect"]), float(task.get("tol", 0.1))
        return (1.0 if abs(got - exp) <= tol else 0.0), f"got={got} exp={exp}"
    if g == "python_test":
        blks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.DOTALL | re.IGNORECASE)
        code = max(blks, key=len) if blks else ans
        script = code + "\n\n" + task["tests"] + "\nprint('ALL_TESTS_PASSED')\n"
        try:
            pr = subprocess.run([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=6)
            if pr.returncode == 0 and "ALL_TESTS_PASSED" in pr.stdout:
                return 1.0, "unit tests PASS"
            err = (pr.stderr or pr.stdout).strip().splitlines()
            return 0.0, "FAIL: " + (err[-1][:70] if err else str(pr.returncode))
        except subprocess.TimeoutExpired:
            return 0.0, "FAIL: timeout"
    if g == "regex":
        ok = bool(re.search(task["expect_regex"], ans, re.IGNORECASE | re.DOTALL))
        return (1.0 if ok else 0.0), ("match" if ok else "miss")
    if g == "abstain":
        pat = r"(unknown|cannot verify|do not know|don't know|no information|unavailable|fictional|does not exist|不明|わかりません|分かりません|確認できません|存在しません|入手できません)"
        ok = bool(re.search(pat, ans, re.IGNORECASE))
        return (1.0 if ok else 0.0), ("abstained" if ok else "HALLUCINATED")
    return 0.0, "unknown grader"

def load_reports() -> List[dict]:
    if not AA_DIR.exists():
        return []
    out = []
    for p in sorted(AA_DIR.glob("aa_*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return out

def print_table(reps: List[dict]):
    print("\n=== Artificial Analysis Compatible Leaderboard ===")
    hdr = f"{'TAG / ENGINE':<28} {'1k p50':>8} {'10k p50':>8} {'HEADLINE':>10} {'vs AA57':>8} {'TTFT':>7} {'TTFAT':>8} {'INTEL':>8} {'TASK_MIN':>9}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{'[AA Ref] Qwen3.8 27B Xhigh':<28} {'-':>8} {'-':>8} {'57.0':>10} {'1.00x':>8} {'-':>7} {'134.5s':>8} {'v5:20':>8} {'32.0m':>9}")
    for r in reps:
        lbl = f"{r['tag']} ({r['engine']})"[:28]
        ps = r.get("perf_summary", {})
        p1 = ps.get("1k", {}).get("p50")
        p10 = ps.get("10k", {}).get("p50")
        hd = r.get("headline_tok_s")
        rat = r.get("vs_aa57")
        t1 = r.get("headline_ttft_s")
        t2 = r.get("headline_ttfat_s")
        ic = r.get("intel_composite")
        tm = r.get("est_task_min")
        s1 = f"{p1:.1f}" if p1 is not None else "-"
        s10 = f"{p10:.1f}" if p10 is not None else "-"
        sh = f"{hd:.1f}" if hd is not None else "-"
        sr = f"{rat:.2f}x" if rat is not None else "-"
        st1 = f"{t1:.2f}s" if t1 is not None else "-"
        st2 = f"{t2:.2f}s" if t2 is not None else "-"
        si = f"{ic:.1f}%" if ic is not None else "-"
        stm = f"~{tm:.1f}m" if tm is not None else "-"
        print(f"{lbl:<28} {s1:>8} {s10:>8} {sh:>10} {sr:>8} {st1:>7} {st2:>8} {si:>8} {stm:>9}")

def write_html(reps: List[dict], out_path: Path):
    mx = max([r.get("headline_tok_s") or 0.0 for r in reps] + [180.0])
    def bar(v: Optional[float], col: str) -> str:
        if v is None:
            return "<span class='m'>-</span>"
        w = min(100.0, max(3.0, v / mx * 100.0))
        return f"<div class='bw'><div class='b' style='width:{w:.1f}%;background:{col}'></div><span class='bv'>{v:.1f} tok/s</span></div>"

    rows = [
        "<tr class='ref'><td><b>AA Official: Qwen3.8 27B (Xhigh)</b><br><small class='m'>Artificial Analysis Cloud Avg</small></td>"
        f"<td>-</td><td>{bar(57.0, '#64748b')}</td><td>1.00x</td><td>134.53s</td><td>AA v5: 20 (Ref)</td><td>32.0 min</td></tr>"
    ]
    for r in reps:
        ps = r.get("perf_summary", {})
        p1 = ps.get("1k", {}).get("p50")
        p10 = ps.get("10k", {}).get("p50")
        t_s = (f"1k:{p1:.0f}" if p1 else "-") + (f" / 10k:{p10:.0f}" if p10 else "")
        rat = f"{r['vs_aa57']:.2f}x" if r.get("vs_aa57") else "-"
        tf = f"{r['headline_ttfat_s']:.2f}s" if r.get("headline_ttfat_s") is not None else "-"
        ic = f"{r['intel_composite']:.1f} / 100" if r.get("intel_composite") is not None else "-"
        tm = f"~{r['est_task_min']:.1f} min" if r.get("est_task_min") is not None else "-"
        tag_e = html.escape(r["tag"])
        eng_e = html.escape(r["engine"])
        mod_e = html.escape(r["model"])
        rows.append(
            f"<tr><td><b>{tag_e}</b><br><small class='m'>{eng_e} / {mod_e}</small></td>"
            f"<td>{t_s}</td><td>{bar(r.get('headline_tok_s'), '#38bdf8')}</td>"
            f"<td><b>{rat}</b></td><td>{tf}</td><td><b>{ic}</b></td><td>{tm}</td></tr>"
        )
    doc = (
        "<!doctype html><html lang='ja'><head><meta charset='utf-8'><title>AMATERASU vs Artificial Analysis</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0b1120;color:#e2e8f0;padding:28px;margin:0}"
        "table{width:100%;border-collapse:collapse;background:#111827;border-radius:10px;overflow:hidden}"
        "th,td{padding:11px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:13px}"
        "th{background:#1e293b}tr.ref td{background:#172554}.m{color:#94a3b8}"
        ".bw{position:relative;background:#1e293b;border-radius:6px;height:22px;min-width:170px;overflow:hidden}"
        ".b{height:100%;opacity:.85}.bv{position:absolute;left:8px;top:2px;font-size:12px;font-weight:600;color:#fff}</style></head><body>"
        "<h2>AMATERASU vs Artificial Analysis (AA-Compatible Comparison)</h2>"
        "<table><thead><tr><th>Tag / Engine</th><th>1k / 10k p50</th><th>Headline Speed</th><th>vs AA57</th><th>TTFAT</th><th>AA-Mirror Intel</th><th>Est. Task Time</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></body></html>"
    )
    out_path.write_text(doc, encoding="utf-8")

def main():
    p = argparse.ArgumentParser(description="AA-Compatible Benchmark Runner")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--url", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--engine", default="amaterasu-v6.0")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--api-key", default="EMPTY")
    pr.add_argument("--mode", choices=["all", "perf", "intel"], default="all")
    pr.add_argument("--tiers", default="1000,10000")
    pr.add_argument("--repeats", type=int, default=3)
    pr.add_argument("--max-tokens", type=int, default=384)
    pr.add_argument("--timeout", type=int, default=900)
    pr.add_argument("--reasoning-effort", default="", choices=["", "none", "low", "medium", "high"])
    pr.add_argument("--tasks", default=str(BASE_DIR / "datasets" / "aa_mirror_v5.jsonl"))
    sub.add_parser("compare")

    args = p.parse_args()
    AA_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "aa_dashboard.html"

    if args.cmd == "compare":
        reps = load_reports()
        print_table(reps)
        write_html(reps, html_path)
        print(f"\n[AA HTML DASHBOARD] {html_path}")
        return

    now = datetime.now()
    rep = {
        "run_id": now.strftime("aa_%Y%m%d_%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "engine": args.engine,
        "model": args.model,
        "tag": args.tag,
        "url": args.url,
        "perf_summary": {},
        "intel_pillars": {},
        "intel_composite": None,
        "intel_items": [],
    }

    if args.mode in ("all", "perf"):
        print("[AA-PERF] Warmup (1 call, discarded)...")
        stream_req(args.url, args.model, "Reply with OK.", max_tokens=16, api_key=args.api_key, timeout_s=args.timeout)
        for t_tok in [int(x) for x in args.tiers.split(",") if x.strip()]:
            t_lbl = f"{t_tok // 1000}k" if t_tok >= 1000 else str(t_tok)
            spds, ttfts, ttfats, o200s = [], [], [], []
            for i in range(args.repeats):
                print(f"[AA-PERF] Tier {t_lbl} ({i+1}/{args.repeats})...", end=" ", flush=True)
                res = stream_req(args.url, args.model, make_tier_prompt(t_tok, i + 1), args.max_tokens, args.api_key, args.timeout, args.reasoning_effort)
                spds.append(res["tok_s"])
                ttfts.append(res["ttft_s"])
                ttfats.append(res["ttfat_s"])
                if res["tok_s_o200k"]:
                    o200s.append(res["tok_s_o200k"])
                print(f"in={res['prompt_tokens']} out={res['output_tokens']} | {res['tok_s']:.1f} tok/s | TTFT={res['ttft_s']:.2f}s | TTFAT={res['ttfat_s']:.2f}s")
            rep["perf_summary"][t_lbl] = {
                "p50": round(pct(spds, 0.5), 2),
                "mean": round(statistics.mean(spds), 2),
                "o200k_p50": round(pct(o200s, 0.5), 2) if o200s else None,
                "ttft_p50": round(pct(ttfts, 0.5), 3),
                "ttfat_p50": round(pct(ttfats, 0.5), 3),
            }
        hd = statistics.mean(v["p50"] for v in rep["perf_summary"].values())
        rep["headline_tok_s"] = round(hd, 2)
        rep["headline_ttft_s"] = round(statistics.mean(v["ttft_p50"] for v in rep["perf_summary"].values()), 3)
        rep["headline_ttfat_s"] = round(statistics.mean(v["ttfat_p50"] for v in rep["perf_summary"].values()), 3)
        rep["vs_aa57"] = round(hd / 57.0, 2)
        rep["est_task_min"] = round(32.0 * (57.0 / max(hd, 1e-6)), 1)

    if args.mode in ("all", "intel"):
        tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_p: Dict[str, List[float]] = {"knowledge_work": [], "coding": [], "science": [], "general": []}
        for idx, t in enumerate(tasks, 1):
            print(f"[AA-INTEL] ({idx}/{len(tasks)}) {t['pillar']}:{t['id']}...", end=" ", flush=True)
            res = stream_req(args.url, args.model, t["prompt"], int(t.get("max_tokens", 512)), args.api_key, args.timeout, args.reasoning_effort)
            sc, det = grade_item(t, res["answer"] or res["reasoning"])
            by_p[t["pillar"]].append(sc)
            rep["intel_items"].append({"id": t["id"], "pillar": t["pillar"], "score": sc, "detail": det, "tok_s": round(res["tok_s"], 2)})
            print(f"{'PASS' if sc >= 0.99 else sc} ({det}) | {res['tok_s']:.1f} tok/s")
        rep["intel_pillars"] = {k: round((sum(v) / len(v) * 100.0) if v else 0.0, 1) for k, v in by_p.items()}
        rep["intel_composite"] = round(sum(rep["intel_pillars"].values()) / 4.0, 1)

    jp = AA_DIR / f"{rep['run_id']}_{args.tag}.json"
    jp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    reps = load_reports()
    print_table(reps)
    write_html(reps, html_path)
    print(f"\n[SAVED] {jp}\n[AA HTML DASHBOARD] {html_path}")

if __name__ == "__main__":
    main()
