import re
import subprocess
from datetime import datetime
from typing import List, Optional, Tuple
from core.schema import BenchRun, GPU_PEAK_BW_GBS, TaskMetric

def decode_auto(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp932", errors="replace")

def run_amaterasu_exe(exe_path: str, extra_args: List[str], cwd: Optional[str] = None) -> Tuple[str, int]:
    cmd = [exe_path] + extra_args
    proc = subprocess.Popen(
        cmd,
        cwd=cwd or None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    chunks: List[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = decode_auto(raw_line)
        print(line, end="", flush=True)
        chunks.append(line)
    rc = proc.wait()
    return "".join(chunks), rc

def _infer_domain(section: str) -> str:
    u = section.upper()
    if "FORK" in u or "PARALLEL" in u:
        return "parallel_fork"
    if "EPSILON" in u or "MARGIN" in u:
        return "eps_spec"
    if "AGENT" in u:
        return "agent_burst"
    if "EDIT BURST" in u:
        return "edit_burst"
    if "THINK-ON" in u or "THINK ON" in u or "THINK_ON" in u:
        return "ja_think_on"
    if "THINK-OFF" in u or "THINK OFF" in u or "THINK_OFF" in u:
        return "ja_think_off"
    if "JAPANESE" in u or "JP" in u or "日本語" in section:
        return "ja_chat"
    if "CODE" in u:
        return "code"
    return "general"

def parse_amaterasu_log(
    log_text: str,
    model_name: str = "qwen3.8-27b",
    gpu: str = "RTX 4090",
    tag: str = "amaterasu",
) -> BenchRun:
    now = datetime.now()
    run = BenchRun(
        run_id=now.strftime("ama_%Y%m%d_%H%M%S"),
        timestamp=now.isoformat(timespec="seconds"),
        engine="amaterasu",
        model=model_name,
        gpu=gpu,
        tag=tag,
    )

    if m := re.search(r"\[AMATERASU\s+(v[\d.]+)\]", log_text):
        run.engine = f"amaterasu-{m.group(1)}"
    if m := re.search(r"Loaded\s+([^\s(]+)", log_text):
        run.extra["draft_checkpoint"] = m.group(1)
    if m := re.search(r"Payload=([\d.]+)\s*GB.*FR-Spec=(\d+)K.*BPE=(\d+)K", log_text):
        run.payload_gb = float(m.group(1))
        run.fr_spec_vocab = int(m.group(2)) * 1000
        run.bpe_vocab = int(m.group(3)) * 1000
    if m := re.search(
        r"PURE M=1.*?([\d.]+)\s*tok/s\s*\(([\d.]+)\s*ms/tok\s*\|\s*effBW=([\d.]+)\s*GB/s",
        log_text,
    ):
        run.m1_tok_s = float(m.group(1))
        run.m1_ms = float(m.group(2))
        run.eff_bw_gbs = float(m.group(3))
        peak = GPU_PEAK_BW_GBS.get(gpu, 1008.0)
        run.mbu_pct = round(run.eff_bw_gbs / peak * 100.0, 2)

    for k, v in re.findall(r"(E4-M8|E4-M12|E4-Tree16|E4-Tree24|E4-Tree32|PL16|PL32|PL64|PL128)=([\d.]+)", log_text):
        run.cycles_ms[k] = float(v)

    for k, v in re.findall(
        r"(1step_layer|1step_lowrank_head|full_Tree\d+_draft\(\d+steps\)|gqa16|dn48|mlp64|norm|lm64|e4_fc64|e4_lay64)=([\d.]+)",
        log_text,
    ):
        run.xray_ms[k] = float(v)

    section = "GENERAL"
    normalized = re.sub(r"(===\s*\[\d+\.)", r"\n\1", log_text)
    normalized = re.sub(r"(\[REQ\s|\[CHRONO/REM\])", r"\n\1", normalized)
    normalized = re.sub(
        r"((?:\[(?:THINK-(?:ON|OFF)[^\]]*|EPS-(?:CODE|JP))\]\s*)?(?:E4-M8|E4-M12|E4-Tree16|E4-Tree24|E4-Tree32|THINK-OFF|THINK-ON|M=1)(?:-eps[\d.]+)?\s*:)",
        r"\n\1",
        normalized,
    )

    for line in normalized.splitlines():
        line = line.strip()
        if not line:
            continue

        if rem_m := re.search(r"\[CHRONO/REM\]\s*rem_hardneg_buffered=(\d+)", line):
            run.extra["rem_hardneg_buffered"] = int(rem_m.group(1))
            continue

        sec_m = re.search(r"===\s*\[\d+\.\s*([^\]]+)\]", line)
        if sec_m:
            section = sec_m.group(1).strip()
            pf_m = re.search(
                r"cold=([\d.]+)ms\s+vs\s+warm=([\d.]+)ms\s*\(([\d.]+)x\s+faster\s*\|\s*reused=(\d+)\s+tok\s*\|\s*Bit-Exact=(PASS|DIFF)",
                line,
            )
            if pf_m:
                run.extra["re_prefill"] = {
                    "cold_ms": float(pf_m.group(1)),
                    "warm_ms": float(pf_m.group(2)),
                    "speedup": float(pf_m.group(3)),
                    "reused_tok": int(pf_m.group(4)),
                    "bit_exact": pf_m.group(5),
                }
                continue

            fork_m = re.search(
                r"\]\s*([\d.]+)\s*eff\s+tok/s\s*\(fork=([\d.]+)ms\s*\|\s*br=\[([0-9,]+)\]\s*\|\s*B0\s+Bit-Exact=(PASS|DIFF)\)",
                line,
            )
            if fork_m:
                eff_tok_s = float(fork_m.group(1))
                fork_ms = float(fork_m.group(2))
                br = [int(x) for x in fork_m.group(3).split(",") if x]
                be = fork_m.group(4)
                run.tasks.append(
                    TaskMetric(
                        task_name=section,
                        domain="parallel_fork",
                        mode=f"{len(br)}x FORK",
                        tok_s=eff_tok_s,
                        speedup_vs_m1=round(eff_tok_s / run.m1_tok_s, 2) if run.m1_tok_s else None,
                        ttft_ms=fork_ms,
                        bit_exact=be,
                    )
                )
                run.extra["parallel_fork"] = {
                    "eff_tok_s": eff_tok_s,
                    "fork_ms": fork_ms,
                    "branches": br,
                    "b0_bit_exact": be,
                }
                continue

            burst_m = re.search(r"\]\s*([\d.]+)\s*tok/s\s*\(([\d.]+)x\)\s*\|\s*tau=([\d.]+)", line)
            if burst_m:
                tok_s, sp, tau = float(burst_m.group(1)), float(burst_m.group(2)), float(burst_m.group(3))
                be_m = re.search(r"Bit-Exact=(PASS|DIFF)", line)
                hist_m = re.search(r"hist=\[([0-9,]+)\]", line)
                hist = [int(x) for x in hist_m.group(1).split(",")] if hist_m else []
                run.tasks.append(
                    TaskMetric(
                        task_name=section,
                        domain=_infer_domain(section),
                        mode="Tree16+PL64",
                        tok_s=tok_s,
                        speedup_vs_m1=sp,
                        tau=tau,
                        bit_exact=be_m.group(1) if be_m else "N/A",
                        hist=hist,
                        zero_accept_rate=(hist[0] / sum(hist)) if (hist and sum(hist) > 0) else None,
                    )
                )
            continue

        m = re.match(
            r"^(?:\[(THINK-(?:ON|OFF)[^\]]*|EPS-(?:CODE|JP))\]\s*)?(E4-M8|E4-M12|E4-Tree16|E4-Tree24|E4-Tree32|THINK-OFF|THINK-ON)(?:-eps([\d.]+))?:\s*([\d.]+)\s*tok/s",
            line,
        )
        if m:
            prefix_tag = (m.group(1) or "").upper()
            mode = m.group(2)
            eps_tag = m.group(3)
            if eps_tag:
                mode = f"{mode}-eps{eps_tag}"
            tok_s = float(m.group(4))
            tau_m = re.search(r"tau=([\d.]+)", line)
            resc_m = re.search(r"resc=(\d+)", line)
            be_m = re.search(r"Bit-Exact=(PASS|DIFF)", line)
            hist_m = re.search(r"hist=\[([0-9,]+)\]", line)
            hist = [int(x) for x in hist_m.group(1).split(",")] if hist_m else []
            zero_r = (hist[0] / sum(hist)) if (hist and sum(hist) > 0) else None

            domain = _infer_domain(section)
            task_name = section
            if "EPS-CODE" in prefix_tag:
                domain = "eps_code"
                task_name = f"[{prefix_tag}]"
            elif "EPS-JP" in prefix_tag:
                domain = "eps_jp"
                task_name = f"[{prefix_tag}]"
            elif "THINK-ON" in prefix_tag or mode == "THINK-ON":
                domain = "ja_think_on"
                task_name = f"[{prefix_tag or 'THINK-ON JP'}]"
                if mode == "THINK-ON":
                    mode = "E4-Tree16"
            elif "THINK-OFF" in prefix_tag or mode == "THINK-OFF":
                domain = "ja_think_off"
                task_name = f"[{prefix_tag or 'THINK-OFF JP'}]"
                if mode == "THINK-OFF":
                    mode = "E4-Tree16"

            run.tasks.append(
                TaskMetric(
                    task_name=task_name,
                    domain=domain,
                    mode=mode,
                    tok_s=tok_s,
                    speedup_vs_m1=round(tok_s / run.m1_tok_s, 2) if run.m1_tok_s else None,
                    tau=float(tau_m.group(1)) if tau_m else None,
                    resc_hits=int(resc_m.group(1)) if resc_m else 0,
                    bit_exact=be_m.group(1) if be_m else ("EPS" if "EPS-" in prefix_tag else "N/A"),
                    hist=hist,
                    zero_accept_rate=zero_r,
                )
            )

    run.diagnostics = diagnose_amaterasu(run)
    return run

def diagnose_amaterasu(run: BenchRun) -> List[str]:
    notes = []
    if run.mbu_pct >= 80.0:
        notes.append(f"[OK-BW] M=1 実効帯域 {run.eff_bw_gbs:.1f} GB/s (MBU {run.mbu_pct:.1f}%) -> ベースGEMVカーネルは物理限界クラス。")
    elif run.mbu_pct > 0:
        notes.append(f"[BOTTLENECK-BW] M=1 MBU {run.mbu_pct:.1f}% -> 重み読み込み効率またはカーネル起動遅延を確認。")

    draft_ms = next((v for k, v in run.xray_ms.items() if k.startswith("full_Tree")), None)
    tree_cyc = run.cycles_ms.get("E4-Tree16")
    if draft_ms and tree_cyc:
        notes.append(
            f"[OK-DRAFT-COST] Tree ドラフト {draft_ms:.2f} ms ({draft_ms/tree_cyc*100:.1f}% of cycle) -> "
            f"200 tok/s 達成に必要な目標 tau = {200.0 * tree_cyc / 1000.0:.2f}"
        )

    for t in run.tasks:
        if t.bit_exact == "DIFF":
            notes.append(f"[WARN-SANITY] `{t.task_name}` / `{t.mode}`: Bit-Exact=DIFF (resc={t.resc_hits})")
        if t.zero_accept_rate is not None and t.zero_accept_rate >= 0.30:
            notes.append(
                f"[BOTTLENECK-TAU] `{t.task_name}` / `{t.mode}`: 0-acc={t.zero_accept_rate*100:.1f}% (tau={t.tau:.2f})"
            )

    pf = run.extra.get("parallel_fork") if isinstance(run.extra, dict) else None
    if isinstance(pf, dict):
        tag = "[OK-PARALLEL]" if pf.get("b0_bit_exact") == "PASS" else "[WARN-PARALLEL]"
        br_cnt = len(pf.get("branches", []))
        notes.append(
            f"{tag} {br_cnt}x FORK: {pf['eff_tok_s']:.2f} eff tok/s "
            f"(fork={pf['fork_ms']:.2f}ms | B0 Bit-Exact={pf.get('b0_bit_exact', 'N/A')})"
        )
    return notes
