import argparse
import concurrent.futures
import html
import json
import math
import re
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CACHE_DIR = BASE_DIR / "datasets" / "std_cache"
USERDATA_DIR = PROJECT_ROOT / "workspace" / "userdata" / "bench_reports"
OUT_DIR = USERDATA_DIR if USERDATA_DIR.exists() else (BASE_DIR / "reports")
RES_DIR = OUT_DIR / "intel10m"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

from _bench_client import _urlopen, _http_get_json, _hf_fetch_rows, _split_think, stream_chat, fork_chat, _majority_vote, batch_chat
def _hf_resolve_config_split(dataset: str, prefer_split: str = "test") -> Tuple[str, str]:
    q = urllib.parse.urlencode({"dataset": dataset})
    data = _http_get_json(f"https://datasets-server.huggingface.co/splits?{q}")
    splits = data.get("splits", [])
    for s in splits:
        if s.get("split") == prefer_split:
            return s["config"], s["split"]
    if splits:
        return splits[0]["config"], splits[0]["split"]
    return "default", prefer_split

def load_or_fetch_datasets(n_mmlu: int, n_math: int, n_code: int) -> Dict[str, List[dict]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[dict]] = {}

    p_mmlu = CACHE_DIR / "mmlu_pro_pool.json"
    if p_mmlu.exists():
        pool = json.loads(p_mmlu.read_text(encoding="utf-8"))
    else:
        print("[FETCH] TIGER-Lab/MMLU-Pro (初回のみキャッシュ作成)...")
        cfg, spl = _hf_resolve_config_split("TIGER-Lab/MMLU-Pro", "test")
        pool = []
        for off in (0, 1500, 3500, 6000, 9000):
            pool.extend(_hf_fetch_rows("TIGER-Lab/MMLU-Pro", cfg, spl, off, 60))
        p_mmlu.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    by_cat: Dict[str, List[dict]] = {}
    for row in pool:
        by_cat.setdefault(row.get("category", "other"), []).append(row)
    cats = sorted(by_cat.keys())
    picked, idx = [], 0
    while len(picked) < min(n_mmlu, len(pool)):
        progressed = False
        for c in cats:
            if idx < len(by_cat[c]) and len(picked) < n_mmlu:
                picked.append(by_cat[c][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    out["mmlu_pro"] = picked

    p_math = CACHE_DIR / "math500_pool.json"
    if p_math.exists():
        mpool = json.loads(p_math.read_text(encoding="utf-8"))
    else:
        print("[FETCH] HuggingFaceH4/MATH-500 (初回のみキャッシュ作成)...")
        cfg, spl = _hf_resolve_config_split("HuggingFaceH4/MATH-500", "test")
        mpool = []
        for off in (0, 100, 200, 300, 400):
            mpool.extend(_hf_fetch_rows("HuggingFaceH4/MATH-500", cfg, spl, off, 100))
        p_math.write_text(json.dumps(mpool, ensure_ascii=False), encoding="utf-8")
    by_lv: Dict[int, List[dict]] = {}
    for row in mpool:
        by_lv.setdefault(int(row.get("level", 3)), []).append(row)
    lvs = sorted(by_lv.keys())
    mpicked, idx = [], 0
    while len(mpicked) < min(n_math, len(mpool)):
        progressed = False
        for lv in lvs:
            if idx < len(by_lv[lv]) and len(mpicked) < n_math:
                mpicked.append(by_lv[lv][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    out["math500"] = mpicked

    p_code = CACHE_DIR / "humaneval_pool.json"
    if p_code.exists():
        cpool = json.loads(p_code.read_text(encoding="utf-8"))
    else:
        print("[FETCH] openai/openai_humaneval (初回のみキャッシュ作成)...")
        cfg, spl = _hf_resolve_config_split("openai/openai_humaneval", "test")
        cpool = _hf_fetch_rows("openai/openai_humaneval", cfg, spl, 0, 100)
        cpool.extend(_hf_fetch_rows("openai/openai_humaneval", cfg, spl, 100, 64))
        p_code.write_text(json.dumps(cpool, ensure_ascii=False), encoding="utf-8")
    if n_code >= len(cpool):
        out["humaneval"] = cpool
    else:
        step = len(cpool) / max(1, n_code)
        out["humaneval"] = [cpool[int(i * step)] for i in range(n_code)]

    return out

def grade_mmlu_pro(ans: str, gold_letter: str) -> Tuple[bool, str]:
    pats = [
        r"FINAL\s*[:=]\s*\(?([A-J])\)?",
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)\s*\(?([A-J])\)?",
        r"\(([A-J])\)\s*\.?\s*$",
        r"\b([A-J])\b\s*\.?\s*$",
    ]
    for pat in pats:
        ms = re.findall(pat, ans, re.IGNORECASE | re.MULTILINE)
        if ms:
            got = ms[-1].upper()
            return (got == gold_letter.upper()), got
    return False, "NONE"

def _extract_last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + 7
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip()

def _norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\%", "").replace("%", "").replace("^\\circ", "").replace("\\circ", "").replace("\\degree", "")
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s

def _to_float_or_none(s: str) -> Optional[float]:
    s_clean = s.replace(",", "").strip("()")
    try:
        return float(s_clean)
    except Exception:
        pass
    m = re.match(r"^\(?([-+]?\d+)\)?/\(?([-+]?\d+)\)?$", s_clean)
    if m and int(m.group(2)) != 0:
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    return None

def grade_math500(ans: str, gold: str) -> Tuple[bool, str]:
    cand = _extract_last_boxed(ans)
    if cand is None:
        m = re.search(r"FINAL\s*[:=]\s*([^\n]+)", ans, re.IGNORECASE)
        cand = m.group(1).strip() if m else ""
    if not cand:
        return False, "NONE"
    nc, ng = _norm_math(cand), _norm_math(gold)
    if nc == ng:
        return True, cand
    fc, fg = _to_float_or_none(nc), _to_float_or_none(ng)
    if fc is not None and fg is not None and abs(fc - fg) <= 1e-4:
        return True, cand
    return False, cand[:40]

def grade_humaneval(ans: str, prompt_stub: str, test_code: str, entry_point: str) -> Tuple[bool, str]:
    blks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.DOTALL | re.IGNORECASE)
    code = max(blks, key=len) if blks else ans
    if f"def {entry_point}" in code:
        head_lines = []
        for ln in prompt_stub.splitlines():
            if ln.startswith("def "):
                break
            head_lines.append(ln)
        full_code = "\n".join(head_lines) + "\n" + code
    else:
        body = "\n".join(("    " + ln if ln.strip() and not ln.startswith(" ") else ln) for ln in code.splitlines())
        full_code = prompt_stub + "\n" + body
    script = full_code + "\n\n" + test_code + f"\n\ncheck({entry_point})\nprint('HE_PASS')\n"
    try:
        pr = subprocess.run([sys.executable, "-I", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=6)
        if pr.returncode == 0 and "HE_PASS" in pr.stdout:
            return True, "PASS"
        err = (pr.stderr or pr.stdout).strip().splitlines()
        return False, (err[-1][:60] if err else f"rc={pr.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"

def load_all_results() -> List[dict]:
    if not RES_DIR.exists():
        return []
    out = []
    for p in sorted(RES_DIR.glob("intel10m_*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return out

def print_leaderboard(rows: List[dict], baseline_tag: str = ""):
    base = next((r for r in reversed(rows) if r.get("tag") == baseline_tag), None) if baseline_tag else None
    print("\n=== Standard 10-Min Intelligence Leaderboard (MMLU-Pro / MATH-500 / HumanEval) ===")
    hdr = f"{'TAG (ENGINE)':<28} {'MMLU-Pro':>9} {'MATH-500':>9} {'HumanEval':>10} {'OVERALL':>9} {'RETENT':>8} {'AVG tok/s':>10} {'TRUNC':>6} {'TIME':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        lbl = f"{r['tag']} ({r['engine']})"[:28]
        sc = r.get("scores", {})
        ov = r.get("overall_pct", 0.0)
        ret = f"{ov / base['overall_pct'] * 100.0:.1f}%" if (base and base.get("overall_pct")) else "-"
        fk = r.get("fork")
        fnote = ""
        if isinstance(fk, dict) and fk.get("k", 1) > 1:
            k = fk["k"]
            b0o = (fk.get("b0_scores") or {}).get("overall_pct", 0.0)
            mjo = (fk.get("maj_scores") or {}).get("overall_pct", 0.0)
            pko = (fk.get("passk_scores") or {}).get("overall_pct", 0.0)
            fnote = f"  [B0={b0o:.1f}% Maj@{k}={mjo:.1f}% pass@{k}={pko:.1f}%]"
        print(
            f"{lbl:<28} {sc.get('mmlu_pro', 0):>8.1f}% {sc.get('math500', 0):>8.1f}% "
            f"{sc.get('humaneval', 0):>9.1f}% {ov:>8.1f}% {ret:>8} "
            f"{r.get('avg_tok_s', 0):>10.1f} {r.get('truncated', 0):>6} {r.get('elapsed_min', 0):>6.1f}m{fnote}"
        )

def write_html(rows: List[dict], out_path: Path):
    trs = []
    for r in rows:
        sc = r.get("scores", {})
        ov = r.get("overall_pct", 0.0)
        tag_e = html.escape(r["tag"])
        eng_e = html.escape(r["engine"])
        mod_e = html.escape(r["model"])
        fk = r.get("fork")
        fnote_html = ""
        if isinstance(fk, dict) and fk.get("k", 1) > 1:
            k = fk["k"]
            b0s = fk.get("b0_scores") or {}
            mjs = fk.get("maj_scores") or {}
            pks = fk.get("passk_scores") or {}
            fnote_html = (
                f"<br><small class='m'>Fork-{k} (B0 / Maj@{k} / pass@{k}): "
                f"MMLU {b0s.get('mmlu_pro',0):.1f}/{mjs.get('mmlu_pro',0):.1f}/{pks.get('mmlu_pro',0):.1f}% | "
                f"MATH {b0s.get('math500',0):.1f}/{mjs.get('math500',0):.1f}/{pks.get('math500',0):.1f}% | "
                f"HE {b0s.get('humaneval',0):.1f}/{pks.get('humaneval',0):.1f}%</small>"
            )
        trs.append(
            f"<tr><td><b>{tag_e}</b><br><small class='m'>{eng_e} / {mod_e}</small>{fnote_html}</td>"
            f"<td><b>{sc.get('mmlu_pro', 0):.1f}%</b></td>"
            f"<td><b>{sc.get('math500', 0):.1f}%</b></td>"
            f"<td><b>{sc.get('humaneval', 0):.1f}%</b></td>"
            f"<td><div class='bw'><div class='b' style='width:{min(100,ov):.1f}%'></div><span class='bv'>{ov:.1f}%</span></div></td>"
            f"<td>{r.get('avg_tok_s', 0):.1f} tok/s</td>"
            f"<td>{r.get('truncated', 0)}</td>"
            f"<td>{r.get('elapsed_min', 0):.1f} min</td></tr>"
        )
    doc = (
        "<!doctype html><html lang='ja'><head><meta charset='utf-8'><title>AMATERASU 10-Min Standard Intelligence Benchmark</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0b1120;color:#e2e8f0;padding:28px;margin:0}"
        "table{width:100%;border-collapse:collapse;background:#111827;border-radius:10px;overflow:hidden}"
        "th,td{padding:11px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:13px}"
        "th{background:#1e293b}.m{color:#94a3b8}"
        ".bw{position:relative;background:#1e293b;border-radius:6px;height:22px;min-width:150px;overflow:hidden}"
        ".b{height:100%;background:#34d399;opacity:.85}.bv{position:absolute;left:8px;top:2px;font-size:12px;font-weight:700;color:#fff}</style></head><body>"
        "<h2>Standard 10-Min Intelligence Benchmark (MMLU-Pro / MATH-500 / HumanEval)</h2>"
        "<table><thead><tr><th>Tag / Engine</th><th>MMLU-Pro (10-opt)</th><th>MATH-500</th><th>HumanEval (Exec)</th><th>Overall Avg</th><th>Avg Speed</th><th>Truncated</th><th>Duration</th></tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></body></html>"
    )
    out_path.write_text(doc, encoding="utf-8")

def main():
    p = argparse.ArgumentParser(description="10-Min Standard Intelligence Benchmark (MMLU-Pro + MATH-500 + HumanEval)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--url", required=True)
    pr.add_argument("--model", required=True)
    pr.add_argument("--engine", default="amaterasu-v6.0")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--api-key", default="EMPTY")
    pr.add_argument("--n-mmlu", type=int, default=30)
    pr.add_argument("--n-math", type=int, default=30)
    pr.add_argument("--n-code", type=int, default=30)
    pr.add_argument("--max-tokens", type=int, default=2048)
    pr.add_argument("--timeout", type=int, default=900)
    pr.add_argument("--reasoning-effort", default="", choices=["", "none", "low", "medium", "high"])
    pr.add_argument("--fork", type=int, default=1, help="Parallel branches via POST /v1/chat/fork (1=single stream, 2..4=fork)")
    pr.add_argument("--fork-temps", default="0.0,0.35,0.65,0.95", help="Comma-separated branch temperatures for --fork")
    pr.add_argument("--enable-thinking", action="store_true", help="Enable <think> mode in /v1/chat/fork or /v1/chat/batch")
    pr.add_argument("--batch", type=int, default=1, help="Independent parallel questions per request via POST /v1/chat/batch (1=off, 4=4-parallel conveyor, 8=8-parallel conveyor)")
    pr.add_argument("--workers", type=int, default=1, help="Parallel HTTP worker threads for OpenAI-compatible servers when --batch 1")
    pr.add_argument("--rp", type=float, default=-1.0, help="Repetition penalty (-1=auto: 1.0 when thinking else 1.05)")

    pc = sub.add_parser("compare")
    pc.add_argument("--baseline", default="", help="Reference tag for Retention% calculation")

    args = p.parse_args()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / "intel10m_dashboard.html"

    if args.cmd == "compare":
        rows = load_all_results()
        print_leaderboard(rows, args.baseline)
        write_html(rows, html_path)
        print(f"\n[INTEL HTML DASHBOARD] {html_path}")
        return

    fork_k = max(1, min(4, int(args.fork)))
    batch_k = 1 if fork_k > 1 else max(1, min(8, int(args.batch)))
    workers_n = 1 if (fork_k > 1 or batch_k > 1) else max(1, min(16, int(args.workers)))
    fork_temps = [float(x.strip()) for x in str(args.fork_temps).split(",") if x.strip()] or [0.0, 0.35, 0.65, 0.95]

    ds = load_or_fetch_datasets(args.n_mmlu, args.n_math, args.n_code)
    total_q = len(ds["mmlu_pro"]) + len(ds["math500"]) + len(ds["humaneval"])
    mode_lbl = f"fork={fork_k} temps={fork_temps[:fork_k]}" if fork_k > 1 else (f"batch={batch_k}" if batch_k > 1 else (f"workers={workers_n}" if workers_n > 1 else "single"))
    print(f"[INTEL-10M] Start ({mode_lbl}): MMLU-Pro={len(ds['mmlu_pro'])}, MATH-500={len(ds['math500'])}, HumanEval={len(ds['humaneval'])} (total={total_q}, max_tokens={args.max_tokens})")

    t_start = time.perf_counter()
    done = 0
    truncated = 0
    all_speeds: List[float] = []
    all_fork_ms: List[float] = []
    all_prefill_ms: List[float] = []
    misses: List[dict] = []
    b0_counts = {"mmlu_pro": [0, 0], "math500": [0, 0], "humaneval": [0, 0]}
    maj_counts = {"mmlu_pro": [0, 0], "math500": [0, 0], "humaneval": [0, 0]}
    passk_counts = {"mmlu_pro": [0, 0], "math500": [0, 0], "humaneval": [0, 0]}

    def _score_dict(cnt_map: Dict[str, List[int]]) -> dict:
        sc = {k: round((v[0] / v[1] * 100.0) if v[1] else 0.0, 1) for k, v in cnt_map.items()}
        sc["overall_pct"] = round(sum(sc.values()) / 3.0, 1)
        return sc

    def _is_trunc_res(r: dict, max_t: int) -> bool:
        return (r["finish_reason"] == "length") or (r["out_tokens"] >= max_t - 4) or (r["out_tokens"] in (1024, 2048) and not r["answer"].strip().endswith((".", "}", "`")))

    def run_suite(suite: str, jobs: List[Tuple[str, str, str, str, int, object, object]]):
        nonlocal done, truncated
        if batch_k > 1 and fork_k <= 1:
            step_n = min(256, len(jobs)) if batch_k >= 4 else batch_k
            for start in range(0, len(jobs), step_n):
                chunk = jobs[start : start + step_n]
                max_t = max(j[4] for j in chunk)
                bres = batch_chat(args.url, args.model, [(j[2], j[3]) for j in chunk], max_t, args.api_key, args.timeout, args.enable_thinking, max_parallel=batch_k, rp=args.rp)
                all_speeds.append(bres["eff_tok_s"])
                all_prefill_ms.append(bres.get("prefill_ms", 0.0))
                for (qid, gold, _sys, _prm, j_max_t, grader, _kf), br in zip(chunk, bres["items"]):
                    ans = br["answer"] or br["reasoning"]
                    ok, got = grader(ans)
                    done += 1
                    b0_counts[suite][0] += int(ok)
                    b0_counts[suite][1] += 1
                    maj_counts[suite][0] += int(ok)
                    maj_counts[suite][1] += 1
                    passk_counts[suite][0] += int(ok)
                    passk_counts[suite][1] += 1
                    is_tr = _is_trunc_res(br, j_max_t)
                    if is_tr:
                        truncated += 1
                    if not ok:
                        misses.append({"suite": suite, "id": qid, "gold": gold, "got": got, "finish": br["finish_reason"], "tail": ans[-120:].replace("\n", " ")})
                    el = time.perf_counter() - t_start
                    eta = (el / done) * (total_q - done)
                    cur_acc = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
                    det = f"got={got[:10]}/exp={gold[:10]}" if gold != "PASS" else got
                    flag = f" [TRUNC! {br['out_tokens']}t]" if is_tr else ""
                    print(
                        f"[{done:>3}/{total_q}] {suite:<9} {'PASS' if ok else 'FAIL':<4} ({det:<18}) | "
                        f"{bres['eff_tok_s']:>5.1f} eff tok/s | {suite}={cur_acc:>5.1f}% | ETA {eta/60:>4.1f}m{flag}"
                    )
            return

        if fork_k <= 1 and workers_n > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers_n) as ex:
                job_futs = [
                    (j, ex.submit(stream_chat, args.url, args.model, j[2], j[3], j[4], args.api_key, args.timeout, args.reasoning_effort, args.enable_thinking, args.rp))
                    for j in jobs
                ]
                res_items = [(j, fut.result()) for j, fut in job_futs]
        else:
            res_items = []
            for j in jobs:
                qid, gold, sys_msg, prompt, max_t, grader, key_fn = j
                if fork_k > 1:
                    res = fork_chat(args.url, args.model, sys_msg, prompt, max_t, fork_k, fork_temps, args.api_key, args.timeout, args.enable_thinking)
                else:
                    res = stream_chat(args.url, args.model, sys_msg, prompt, max_t, args.api_key, args.timeout, args.reasoning_effort, args.enable_thinking, args.rp)
                res_items.append((j, res))

        for (qid, gold, sys_msg, prompt, max_t, grader, key_fn), res in res_items:
            if fork_k > 1:
                branches = res["branches"]
                all_fork_ms.append(res.get("fork_ms", 0.0))
            else:
                branches = [res]

            br_graded = []
            for br in branches:
                ans_b = br["answer"] or br["reasoning"]
                ok_b, got_b = grader(ans_b)
                br_graded.append((ok_b, got_b, br))

            b0_ok, b0_got, _ = br_graded[0]
            passk_ok = any(x[0] for x in br_graded)
            if len(br_graded) == 1:
                maj_ok, maj_got = b0_ok, b0_got
            elif key_fn is None:
                maj_ok = passk_ok
                maj_got = "PASS" if passk_ok else b0_got
            else:
                vote_items = [(valid, key, ok_b, got_b) for ok_b, got_b, _ in br_graded for valid, key in [key_fn(got_b)]]
                maj_ok, maj_got = _majority_vote(vote_items)

            done += 1
            b0_counts[suite][0] += int(b0_ok)
            b0_counts[suite][1] += 1
            maj_counts[suite][0] += int(maj_ok)
            maj_counts[suite][1] += 1
            passk_counts[suite][0] += int(passk_ok)
            passk_counts[suite][1] += 1
            all_speeds.append(res["tok_s"])

            is_trunc = _is_trunc_res(res, max_t)
            if is_trunc:
                truncated += 1

            if not maj_ok:
                ans0 = res["answer"] or res["reasoning"]
                misses.append({"suite": suite, "id": qid, "gold": gold, "got": maj_got, "b0": b0_got, "finish": res["finish_reason"], "tail": ans0[-120:].replace("\n", " ")})

            el = time.perf_counter() - t_start
            eta = (el / done) * (total_q - done)
            flag = f" [TRUNC! {res['out_tokens']}t]" if is_trunc else ""
            if fork_k > 1:
                cur_maj = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
                cur_b0 = b0_counts[suite][0] / b0_counts[suite][1] * 100.0
                cur_pk = passk_counts[suite][0] / passk_counts[suite][1] * 100.0
                det = f"maj={maj_got[:7]} b0={b0_got[:7]} p{fork_k}={'Y' if passk_ok else 'N'}"
                print(
                    f"[{done:>3}/{total_q}] {suite:<9} {'PASS' if maj_ok else 'FAIL':<4} ({det:<22}) | "
                    f"{res['tok_s']:>5.1f} eff tok/s | Maj={cur_maj:>5.1f}% (B0={cur_b0:>4.0f}% P{fork_k}={cur_pk:>4.0f}%) | ETA {eta/60:>4.1f}m{flag}"
                )
            else:
                cur_acc = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
                det = f"got={maj_got[:10]}/exp={gold[:10]}" if gold != "PASS" else maj_got
                print(
                    f"[{done:>3}/{total_q}] {suite:<9} {'PASS' if maj_ok else 'FAIL':<4} ({det:<18}) | "
                    f"{res['tok_s']:>5.1f} tok/s | {suite}={cur_acc:>5.1f}% | ETA {eta/60:>4.1f}m{flag}"
                )

    letters = "ABCDEFGHIJ"
    mmlu_jobs = []
    for row in ds["mmlu_pro"]:
        opts_txt = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"][:10]))
        prompt = (
            f"Answer the following multiple-choice question. Think concisely, then put the single capital letter on the last line as `FINAL: X`.\n\n"
            f"Question: {row['question']}\n\nOptions:\n{opts_txt}"
        )
        mmlu_jobs.append((
            str(row.get("question_id")),
            row["answer"],
            "You are an expert problem solver.",
            prompt,
            args.max_tokens,
            lambda a, gold=row["answer"]: grade_mmlu_pro(a, gold),
            lambda g: (g != "NONE", g),
        ))

    math_jobs = []
    for idx, row in enumerate(ds["math500"]):
        prompt = (
            f"Solve the math problem step by step concisely. Put ONLY the final simplified answer inside \\boxed{{...}} on the last line.\n\n"
            f"Problem: {row['problem']}"
        )
        math_jobs.append((
            f"m{idx}_L{row.get('level')}",
            str(row["answer"]),
            "You are a mathematics expert.",
            prompt,
            args.max_tokens,
            lambda a, gold=row["answer"]: grade_math500(a, gold),
            lambda g: (g != "NONE", _norm_math(g)),
        ))

    he_jobs = []
    for row in ds["humaneval"]:
        prompt = (
            f"Complete the following Python function. Output ONLY the complete valid Python implementation inside a ```python``` code block.\n\n"
            f"```python\n{row['prompt']}\n```"
        )
        he_jobs.append((
            row["task_id"],
            "PASS",
            "You are an expert Python programmer.",
            prompt,
            min(args.max_tokens, 1536),
            lambda a, prm=row["prompt"], tst=row["test"], ep=row["entry_point"]: grade_humaneval(a, prm, tst, ep),
            None,
        ))

    if batch_k >= 4 and fork_k <= 1:
        lpt_jobs = [("math500", j) for j in math_jobs] + [("mmlu_pro", j) for j in mmlu_jobs] + [("humaneval", j) for j in he_jobs]
        for start in range(0, len(lpt_jobs), 256):
            chunk = lpt_jobs[start : start + 256]
            max_t = max(j[4] for _s, j in chunk)
            bres = batch_chat(args.url, args.model, [(j[2], j[3]) for _s, j in chunk], max_t, args.api_key, args.timeout, args.enable_thinking, max_parallel=batch_k, rp=args.rp)
            all_speeds.append(bres["eff_tok_s"])
            all_prefill_ms.append(bres.get("prefill_ms", 0.0))
            for (suite, (qid, gold, _sys, _prm, j_max_t, grader, _kf)), br in zip(chunk, bres["items"]):
                ans = br["answer"] or br["reasoning"]
                ok, got = grader(ans)
                done += 1
                b0_counts[suite][0] += int(ok)
                b0_counts[suite][1] += 1
                maj_counts[suite][0] += int(ok)
                maj_counts[suite][1] += 1
                passk_counts[suite][0] += int(ok)
                passk_counts[suite][1] += 1
                is_tr = _is_trunc_res(br, max_t)
                if is_tr:
                    truncated += 1
                if not ok:
                    misses.append({"suite": suite, "id": qid, "gold": gold, "got": got, "finish": br["finish_reason"], "tail": ans[-120:].replace("\n", " ")})
                el = time.perf_counter() - t_start
                eta = (el / done) * (total_q - done)
                cur_acc = maj_counts[suite][0] / maj_counts[suite][1] * 100.0
                det = f"got={got[:10]}/exp={gold[:10]}" if gold != "PASS" else got
                flag = f" [TRUNC! {br['out_tokens']}t]" if is_tr else ""
                print(
                    f"[{done:>3}/{total_q}] {suite:<9} {'PASS' if ok else 'FAIL':<4} ({det:<18}) | "
                    f"{bres['eff_tok_s']:>5.1f} eff tok/s | {suite}={cur_acc:>5.1f}% | ETA {eta/60:>4.1f}m{flag}"
                )
    else:
        run_suite("mmlu_pro", mmlu_jobs)
        run_suite("math500", math_jobs)
        run_suite("humaneval", he_jobs)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    counts = maj_counts
    maj_full = _score_dict(maj_counts)
    overall = maj_full["overall_pct"]
    scores = {k: maj_full[k] for k in ("mmlu_pro", "math500", "humaneval")}
    now = datetime.now()
    rec = {
        "run_id": now.strftime("intel10m_%Y%m%d_%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "engine": args.engine,
        "model": args.model,
        "tag": args.tag,
        "counts": counts,
        "scores": scores,
        "overall_pct": overall,
        "avg_tok_s": round(statistics.mean(all_speeds), 2) if all_speeds else 0.0,
        "truncated": truncated,
        "elapsed_min": round(elapsed_min, 2),
        "sample_misses": misses,
    }
    if fork_k > 1:
        b0_full = _score_dict(b0_counts)
        pk_full = _score_dict(passk_counts)
        rec["fork"] = {
            "k": fork_k,
            "temps": fork_temps[:fork_k],
            "b0_scores": b0_full,
            "maj_scores": maj_full,
            "passk_scores": pk_full,
            "avg_eff_tok_s": rec["avg_tok_s"],
            "avg_fork_ms": round(statistics.mean(all_fork_ms), 2) if all_fork_ms else 0.0,
        }
        print(f"\n=== Parallel Fork-{fork_k} Quality Summary (B0 pass@1 vs Maj@{fork_k} vs pass@{fork_k}) ===")
        print(f"{'Metric':<14} {'MMLU-Pro':>10} {'MATH-500':>10} {'HumanEval':>11} {'OVERALL':>10}")
        print("-" * 58)
        for nm, sd in ((f"B0 (pass@1)", b0_full), (f"Maj@{fork_k}", maj_full), (f"pass@{fork_k}", pk_full)):
            print(f"{nm:<14} {sd['mmlu_pro']:>9.1f}% {sd['math500']:>9.1f}% {sd['humaneval']:>10.1f}% {sd['overall_pct']:>9.1f}%")
        print(f"Avg eff throughput: {rec['avg_tok_s']:.1f} eff tok/s | Avg fork setup: {rec['fork']['avg_fork_ms']:.2f} ms")

    elif batch_k > 1:
        rec["batch"] = {
            "k": batch_k,
            "avg_eff_tok_s": rec["avg_tok_s"],
            "avg_prefill_ms": round(statistics.mean(all_prefill_ms), 2) if all_prefill_ms else 0.0,
        }
        print(f"\n=== Independent Batch-{batch_k} Summary: avg={rec['avg_tok_s']:.1f} eff tok/s | avg_prefill={rec['batch']['avg_prefill_ms']:.2f} ms | Overall={overall:.1f}% ({elapsed_min:.2f} min) ===")

    jp = RES_DIR / f"{rec['run_id']}_{args.tag}.json"
    jp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    if misses:
        print("\n--- Miss Diagnostics (First 5) ---")
        for m in misses[:5]:
            print(f"  [{m['suite']}:{m['id']}] gold={m['gold']} | got={m['got']} | finish={m['finish']} | tail=...{m['tail']}")

    rows = load_all_results()
    print_leaderboard(rows)
    write_html(rows, html_path)
    print(f"\n[SAVED] {jp}\n[INTEL HTML DASHBOARD] {html_path}")

from intel_fetch import load_or_fetch_datasets  # fast CDN loader

if __name__ == "__main__":
    main()
