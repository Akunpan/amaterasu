import argparse
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

AMATERASU_ROOT = BASE_DIR.parent
WORKSPACE_DIR = AMATERASU_ROOT / "workspace"
os.environ.update(
    {
        "HF_HOME": str(WORKSPACE_DIR / "hf_cache"),
        "HUGGINGFACE_HUB_CACHE": str(WORKSPACE_DIR / "hf_cache" / "hub"),
        "TORCH_HOME": str(WORKSPACE_DIR / "torch_cache"),
        "CUDA_CACHE_PATH": str(WORKSPACE_DIR / "cuda_cache"),
        "PIP_CACHE_DIR": str(WORKSPACE_DIR / "pip_cache"),
        "TRITON_CACHE_DIR": str(WORKSPACE_DIR / "triton_cache"),
        "XDG_CACHE_HOME": str(WORKSPACE_DIR / "xdg_cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from adapters.amaterasu import decode_auto, parse_amaterasu_log, run_amaterasu_exe
from adapters.openai_engine import run_openai_suite
from core.compare import generate_html_dashboard, print_compare_tables, print_diff_two
from core.schema import BenchStore, render_markdown_report

REPORT_DIR = WORKSPACE_DIR / "userdata" / "bench_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = REPORT_DIR / "history.sqlite"

def _resolve_amaterasu_defaults():
    exe = WORKSPACE_DIR / "bin" / "amaterasu.exe"
    models_dir = WORKSPACE_DIR / "models"
    amas = (
        sorted(models_dir.glob("*super*.ama"))
        or sorted(models_dir.glob("*3.8*.ama"))
        or sorted(models_dir.glob("*.ama"))
    )
    amads = (
        sorted(models_dir.glob("*megajp*.amae4"))
        or sorted(models_dir.glob("*super*e4*.amae4"))
        or sorted(models_dir.glob("*.amae4"))
        or sorted(models_dir.glob("*dflash2*.amad"))
        or sorted(models_dir.glob("*.amad"))
    )
    return exe, (amas[0] if amas else None), (amads[0] if amads else None)

def main():
    p = argparse.ArgumentParser(description="AMATERASU Universal LLM Benchmark Suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ama = sub.add_parser("amaterasu", help="Run amaterasu.exe, read --stdin, or parse --log-file")
    p_ama.add_argument("--exe", default="")
    p_ama.add_argument("--cwd", default="")
    p_ama.add_argument("--log-file", default="")
    p_ama.add_argument("--stdin", action="store_true")
    p_ama.add_argument("--model", default="qwen3.8-27b-super")
    p_ama.add_argument("--gpu", default="RTX 4090")
    p_ama.add_argument("--tag", default="v6.0")
    p_ama.add_argument("--exe-args", nargs=argparse.REMAINDER, default=[])

    p_oss = sub.add_parser("openai", help="Benchmark any OpenAI-compatible OSS engine (speed + brain)")
    p_oss.add_argument("--url", required=True, help="e.g. http://127.0.0.1:8000/v1")
    p_oss.add_argument("--model", required=True)
    p_oss.add_argument("--engine", default="oss-engine")
    p_oss.add_argument("--prompts", default=str(BASE_DIR / "datasets" / "prompts.jsonl"))
    p_oss.add_argument("--gpu", default="RTX 4090")
    p_oss.add_argument("--tag", default="oss")

    p_cmp = sub.add_parser("compare", help="Compare runs side-by-side (AMATERASU & OSS)")
    p_cmp.add_argument("--limit", type=int, default=15)
    p_cmp.add_argument("--html", action="store_true", help="Also generate bench_reports/dashboard.html")

    p_diff = sub.add_parser("diff", help="Detailed delta between two runs (by run_id or tag; default latest 2)")
    p_diff.add_argument("base", nargs="?", default="")
    p_diff.add_argument("cand", nargs="?", default="")

    p_dash = sub.add_parser("dashboard", help="Generate HTML comparison dashboard")
    p_dash.add_argument("--limit", type=int, default=30)

    sub.add_parser("history", help="Show recent benchmark runs")
    sub.add_parser("prune", help="Remove failed (0.00 tok/s) runs")
    p_del = sub.add_parser("delete", help="Delete a specific run by run_id")
    p_del.add_argument("run_id")

    p_ref = sub.add_parser("build-kl-ref", help="Build offline BF16 logits reference cache")
    p_ref.add_argument("--model-id", required=True)
    p_ref.add_argument("--prompts", default=str(BASE_DIR / "datasets" / "prompts.jsonl"))
    p_ref.add_argument("--out", default=str(REPORT_DIR / "bf16_ref"))

    args = p.parse_args()
    store = BenchStore(DB_PATH)

    if args.cmd == "prune":
        n = store.prune_failed()
        print(f"Pruned {n} failed run(s).")
        return

    if args.cmd == "delete":
        n = store.delete_run(args.run_id)
        print(f"Deleted {n} run(s).")
        return

    if args.cmd == "history":
        rows = store.list_recent(20)
        if not rows:
            print("No runs saved yet.")
            return
        print(f"{'RUN_ID':<22} {'ENGINE':<16} {'MODEL':<24} {'TAG':<18} {'M1 tok/s':>9} {'effBW':>8}")
        for r in rows:
            print(f"{r['run_id']:<22} {r['engine'][:16]:<16} {r['model'][:24]:<24} {r['tag'][:18]:<18} {r['m1_tok_s']:>9.2f} {r['eff_bw_gbs']:>8.1f}")
        return

    if args.cmd in ("compare", "dashboard"):
        rows = store.list_recent(args.limit)
        runs_data = [store.load_run(r["run_id"]) for r in reversed(rows)]
        runs_data = [d for d in runs_data if d]
        if args.cmd == "compare":
            print_compare_tables(runs_data)
        if args.cmd == "dashboard" or getattr(args, "html", False):
            out_html = REPORT_DIR / "dashboard.html"
            generate_html_dashboard(runs_data, out_html)
            print(f"\n[HTML DASHBOARD] {out_html}")
        return

    if args.cmd == "diff":
        if args.base and args.cand:
            b = store.load_run(args.base)
            c = store.load_run(args.cand)
            if not b or not c:
                print("指定された run_id または tag が見つかりません。", file=sys.stderr)
                sys.exit(1)
        else:
            latest = store.load_latest_two()
            if len(latest) < 2:
                print("差分表示には最低2件のランが必要です。", file=sys.stderr)
                sys.exit(1)
            c, b = latest[0], latest[1]
        print_diff_two(b, c)
        return

    if args.cmd == "build-kl-ref":
        from suites.quant_kl import build_bf16_ref
        build_bf16_ref(args.model_id, Path(args.prompts), Path(args.out))
        return

    prev_runs = store.load_latest_two()
    prev = prev_runs[0] if prev_runs else None

    if args.cmd == "amaterasu":
        if args.stdin:
            log_text = decode_auto(sys.stdin.buffer.read())
            (REPORT_DIR / "last_amaterasu.log").write_text(log_text, encoding="utf-8")
        elif args.log_file:
            log_text = decode_auto(Path(args.log_file).read_bytes())
        else:
            fwd = list(args.exe_args)
            if fwd and fwd[0] == "--":
                fwd = fwd[1:]
            if args.exe:
                exe_path = args.exe
                cmd_args = fwd
            else:
                exe, mp, dp = _resolve_amaterasu_defaults()
                if not exe.exists() or mp is None or not mp.exists():
                    print(f"Auto-resolve failed (exe={exe}, model={mp}). Build/convert first or pass --exe.", file=sys.stderr)
                    sys.exit(1)
                exe_path = str(exe)
                cmd_args = [str(mp), "--bench"] + (["--draft", str(dp)] if dp and "--draft" not in fwd else []) + fwd
            print(f"[RUN] {exe_path} {' '.join(cmd_args)}")
            log_text, rc = run_amaterasu_exe(exe_path, cmd_args, cwd=args.cwd or str(AMATERASU_ROOT))
            (REPORT_DIR / "last_amaterasu.log").write_text(log_text, encoding="utf-8")
            if rc != 0:
                print(f"\n[ERROR] amaterasu.exe exited with code {rc}", file=sys.stderr)

        run = parse_amaterasu_log(log_text, model_name=args.model, gpu=args.gpu, tag=args.tag)
        if not run.tasks and run.m1_tok_s == 0.0:
            print("\n[WARN] ログからベンチ指標を検出できませんでした。")
            print("\n".join(log_text.splitlines()[:25]))
            sys.exit(1)

    elif args.cmd == "openai":
        run = run_openai_suite(
            base_url=args.url,
            model=args.model,
            prompts_jsonl=Path(args.prompts),
            engine_name=args.engine,
            gpu=args.gpu,
            tag=args.tag,
        )

    store.save(run)
    md = render_markdown_report(run, prev=prev)
    out_md = REPORT_DIR / f"{run.run_id}.md"
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[SAVED] SQLite: {DB_PATH} | Markdown: {out_md}")

    all_rows = store.list_recent(30)
    all_data = [store.load_run(r["run_id"]) for r in reversed(all_rows)]
    generate_html_dashboard([d for d in all_data if d], REPORT_DIR / "dashboard.html")

if __name__ == "__main__":
    main()
