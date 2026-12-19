# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, re, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "workspace" / "bin"
MODELS_DIR = ROOT_DIR / "workspace" / "models"
REPORTS_DIR = ROOT_DIR / "workspace" / "userdata" / "bench_reports" / "qwen4_ja_synergy"
_CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")
_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
JP_PROBES = [
    "量子コンピュータと従来のコンピュータの決定的な違いを、高校生にもわかるように3つのポイントで説明してください。",
    "東京から大阪へ出張する際の最適な移動手段を、新幹線と飛行機のコスト・時間・快適性の観点で比較してください。",
    "データベースのインデックスが検索を高速化する仕組みと、逆に遅くなるケースを具体例つきで解説してください。",
    "日本の少子高齢化が地方の公共交通機関に与える影響と、実用的な対策案を3つ提案してください。",
    "コーヒーの浅煎りと深煎りで風味やカフェイン量がどう変わるか、焙煎の化学反応を交えて説明してください。",
    "大規模言語モデルにおける量子化（INT4 / FP8）の仕組みと、精度劣化を抑える代表的な手法をわかりやすく紹介してください。",
    "リモートワーク中心のソフトウェア開発チームで、コミュニケーション不足による手戻りを防ぐ運用ルールを提案してください。",
    "台風が発生してから日本列島に接近・消滅するまでのメカニズムを、海水温や偏西風との関係に触れながら説明してください。",
    "初心者が資産形成を始める際に、NISAとiDeCoをどう使い分けるべきかメリット・デメリットを整理してください。",
    "C++のスマートポインタ（unique_ptrとshared_ptr）の使い分けと、循環参照によるメモリリークの回避方法を教えてください。",
    "睡眠の質を改善するために、就寝前の光・カフェイン・体温調節の3つの観点で科学的なアドバイスをください。",
    "江戸時代の参勤交代が日本の交通網や地方経済に与えたプラス面とマイナス面を簡潔にまとめてください。",
]

def audit_text(text: str) -> dict:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    non_sjis = 0
    flagged_chars = []
    for ch in _CJK_RE.findall(clean):
        try:
            ch.encode("cp932")
        except UnicodeEncodeError:
            non_sjis += 1
            if len(flagged_chars) < 8: flagged_chars.append(ch)
    no_kana_sents = 0
    for sent in re.split(r"[。\n!?！？]+", clean):
        s = sent.strip()
        if len(s) >= 15 and len(_CJK_RE.findall(s)) >= 6 and not _KANA_RE.search(s): no_kana_sents += 1
    return {
        "chars": len(clean),
        "non_sjis": non_sjis,
        "flagged_sample": "".join(flagged_chars),
        "no_kana_sents": no_kana_sents,
        "nonempty": len(clean) > 0,
    }

def query_server(url: str, prompt: str, max_tokens: int, temp: float, reasoning_effort: str) -> tuple[str, dict]:
    body = json.dumps({
        "model": "amaterasu-qwen4",
        "messages": [{"role": "system", "content": "あなたは親切で正確な日本語アシスタントです。自然な日本語で回答してください。"}, {"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.9,
        "repetition_penalty": 1.05,
        "reasoning_effort": reasoning_effort,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8", errors="replace"))
    txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    st = d.get("amaterasu_stats") or {}
    return txt, st

def run_probe_suite(url: str, tag: str, max_tokens: int, temp: float, reasoning_effort: str, out_path: Path | None) -> dict:
    tot_chars = 0
    tot_non_sjis = 0
    resp_flagged = 0
    tot_no_kana = 0
    tps_list = []
    tau_list = []
    details = []
    t0 = time.perf_counter()
    for i, prm in enumerate(JP_PROBES, 1):
        txt, st = query_server(url, prm, max_tokens, temp, reasoning_effort)
        au = audit_text(txt)
        tot_chars += au["chars"]
        tot_non_sjis += au["non_sjis"]
        if au["non_sjis"] > 0: resp_flagged += 1
        tot_no_kana += au["no_kana_sents"]
        tps = float(st.get("tok_s") or 0.0)
        if tps > 0: tps_list.append(tps)
        tau = st.get("tau")
        if isinstance(tau, (int, float)) and tau > 0: tau_list.append(float(tau))
        details.append({"idx": i, **au, "tok_s": tps, "tau": tau})
        print(f"  [{tag} {i:2d}/{len(JP_PROBES)}] chars={au['chars']:4d} non_sjis={au['non_sjis']:2d} ({au['flagged_sample']}) no_kana={au['no_kana_sents']} | {tps:6.1f} tok/s", flush=True)
    per_1k = (1000.0 * tot_non_sjis / max(1, tot_chars))
    avg_tps = sum(tps_list) / max(1, len(tps_list))
    avg_tau = sum(tau_list) / len(tau_list) if tau_list else None
    summary = {
        "tag": tag,
        "prompts": len(JP_PROBES),
        "total_chars": tot_chars,
        "non_sjis_chars": tot_non_sjis,
        "non_sjis_per_1k": round(per_1k, 3),
        "flagged_responses": f"{resp_flagged}/{len(JP_PROBES)}",
        "no_kana_sentences": tot_no_kana,
        "avg_tok_s": round(avg_tps, 2),
        "avg_tau": round(avg_tau, 3) if avg_tau is not None else None,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"\n=== SUMMARY ({tag}) ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": summary, "details": details}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

def wait_for_server(url: str, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    deadline = time.time() + timeout_s
    models_url = f"{url.rstrip('/')}/models"
    while time.time() < deadline:
        if proc.poll() is not None: raise RuntimeError(f"amaterasu_qwen4.exe exited prematurely with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(models_url, timeout=3) as r:
                if r.status == 200: return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for Qwen4 server at {models_url}")

def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None: return
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass
    time.sleep(2.0)

def run_matrix(args) -> None:
    exe = BIN_DIR / "amaterasu_qwen4.exe"
    if not exe.is_file(): sys.exit(f"Missing {exe}; run build_qwen4_full first.")
    base_ama = Path(args.base_ama)
    lora_ama = Path(args.lora_ama) if args.lora_ama else None
    ple = Path(args.ple) if args.ple else None
    mtp = Path(args.mtp) if args.mtp else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs: list[tuple[str, Path, str]] = []
    if base_ama.is_file():
        configs.append(("base_off", base_ama, "off"))
        configs.append(("base_auto", base_ama, "auto"))
    else: sys.exit(f"Base model not found: {base_ama}")
    if lora_ama and lora_ama.is_file():
        configs.append(("lora_off", lora_ama, "off"))
        configs.append(("lora_auto", lora_ama, "auto"))
    else: print(f"[WARN] LoRA model not found ({lora_ama}); running Base-only configs.", flush=True)
    url = f"http://127.0.0.1:{args.port}/v1"
    summaries = []
    for tag, ama_path, ja_guard in configs:
        cmd = [
            str(exe),
            str(ama_path),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--kv-bits", "4",
            "--draft-k", "2",
            "--eps", "0.0",
            "--answer-room", "auto",
        ]
        if ple and ple.is_file(): cmd += ["--ple", str(ple)]
        if mtp and mtp.is_file(): cmd += ["--mtp", str(mtp)]
        if ja_guard != "auto": cmd += ["--ja-guard", ja_guard]
        print(f"\n[MATRIX] Launching {tag}: {' '.join(cmd)}", flush=True)
        log_path = out_dir / f"{tag}_server.log"
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), stdout=lf, stderr=subprocess.STDOUT)
            try:
                wait_for_server(url, proc)
                print(f"[MATRIX] Server ready for {tag}, running {len(JP_PROBES)} JP probes...", flush=True)
                s = run_probe_suite(url, tag, args.max_tokens, args.temp, args.reasoning_effort, out_dir / f"{tag}.json")
                s["ama"] = ama_path.name
                s["ja_guard"] = ja_guard
                summaries.append(s)
            finally:
                stop_server(proc)
    print("\n=== 4-WAY SYNERGY MATRIX ===", flush=True)
    print(f"{'Tag':<12} {'ja_guard':<8} {'non_sjis/1k':>11} {'Flagged':>9} {'NoKana':>7} {'tok/s':>8} {'tau':>6}", flush=True)
    for s in summaries:
        tau_s = f"{s['avg_tau']:.2f}" if s.get("avg_tau") is not None else "-"
        print(f"{s['tag']:<12} {s['ja_guard']:<8} {s['non_sjis_per_1k']:>11.3f} {s['flagged_responses']:>9} {s['no_kana_sentences']:>7d} {s['avg_tok_s']:>8.1f} {tau_s:>6}", flush=True)
    (out_dir / "matrix_summary.json").write_text(json.dumps({"results": summaries}, indent=2, ensure_ascii=False), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser(description="Evaluate Simplified-Chinese leakage & speed on Qwen4 server")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--base-ama", default=str(MODELS_DIR / "qwen4-35b-a3b-u4all-gptq.ama"))
    ap.add_argument("--lora-ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--mtp", default=str(MODELS_DIR / "qwen4-35b-a3b.amamtp"))
    ap.add_argument("--port", type=int, default=18544)
    ap.add_argument("--out-dir", default=str(REPORTS_DIR))
    ap.add_argument("--url", default="http://127.0.0.1:18500/v1")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--reasoning-effort", default="off", choices=("off", "low", "high"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.matrix: run_matrix(args)
    else:
        run_probe_suite(args.url, args.tag, args.max_tokens, args.temp, args.reasoning_effort, Path(args.out) if args.out else None)
if __name__ == "__main__": main()
