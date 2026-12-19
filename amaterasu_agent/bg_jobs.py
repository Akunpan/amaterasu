# -*- coding: utf-8 -*-
"""AMATERASU Phase 2 Runtime: Auto-Park BgJobManager (5s auto-BG), rg fast search, 3-layer PromptCompiler & Prewarm."""
from __future__ import annotations

import json, os, re, shutil, subprocess, threading, time, urllib.request, uuid
from pathlib import Path
from typing import Any

_GPU_CMD_RX = re.compile(
    r"(?:nvcc\b|amaterasu(?:_qwen4)?\.exe|distill_[a-z0-9_]+\.py|train_[a-z0-9_]+\.py|qwen4_gptq\.py|qwen4_portable\.py\s+(?:convert|build)|pytest[^\n]*--gpu|torch\.cuda)",
    re.I,
)
_HEAVY_CPU_RX = re.compile(r"(?:cmake\b|msbuild\b|ninja\b|cargo\s+build|npm\s+run\s+build|pytest\b|unittest\b)", re.I)
_STATE_BLOCK_RX = re.compile(r"\n*<harness_state>.*?</harness_state>\s*$", re.S)

def classify_command_resource(cmd: str, hint: str = "auto") -> str:
    h = (hint or "auto").strip().lower()
    if h in ("cpu_light", "cpu_heavy", "gpu_exclusive"):
        return h
    if _GPU_CMD_RX.search(cmd or ""):
        return "gpu_exclusive"
    if _HEAVY_CPU_RX.search(cmd or ""):
        return "cpu_heavy"
    return "cpu_light"

class BgJobManager:
    """Runs commands with 5s auto-backgrounding and Auto-Park/Wake coordination for GPU-exclusive tasks."""

    def __init__(self, sandbox_mgr: Any, resident: Any = None, bg_after_s: float = 5.0) -> None:
        self.sandbox_mgr = sandbox_mgr
        self.resident = resident
        self.bg_after_s = float(bg_after_s)
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def run_or_background(
        self,
        sb_id: str,
        cmd: str,
        cwd_rel: str,
        timeout: float,
        stop_event: threading.Event,
        resource: str = "auto",
        bg_after_s: float | None = None,
    ) -> dict[str, Any]:
        res_kind = classify_command_resource(cmd, resource)
        wait_s = self.bg_after_s if bg_after_s is None else float(bg_after_s)
        job_id = f"bg_{uuid.uuid4().hex[:8]}"
        done_ev = threading.Event()
        job_stop = threading.Event()
        rec: dict[str, Any] = {
            "job_id": job_id,
            "cmd": cmd,
            "cwd": cwd_rel,
            "resource": res_kind,
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "result": None,
            "stop_event": job_stop,
            "done_event": done_ev,
        }
        with self._lock:
            self._jobs[job_id] = rec

        def _worker() -> None:
            parked = False
            try:
                if res_kind == "gpu_exclusive" and self.resident is not None and hasattr(self.resident, "park_now"):
                    with self._gpu_lock:
                        try:
                            self.resident.park_now()
                            parked = True
                        except Exception:
                            parked = False
                        res = self.sandbox_mgr.run_command(sb_id, cmd, cwd_rel=cwd_rel, timeout=timeout, stop_event=job_stop)
                else:
                    res = self.sandbox_mgr.run_command(sb_id, cmd, cwd_rel=cwd_rel, timeout=timeout, stop_event=job_stop)
                with self._lock:
                    rec["result"] = res
                    rec["status"] = "stopped" if job_stop.is_set() else ("succeeded" if res.get("ok") else "failed")
                    rec["finished_at"] = time.time()
            except Exception as e:
                with self._lock:
                    rec["result"] = {"ok": False, "error": str(e), "exit_code": -1}
                    rec["status"] = "failed"
                    rec["finished_at"] = time.time()
            finally:
                if parked and self.resident is not None and hasattr(self.resident, "wake_now"):
                    try:
                        self.resident.wake_now()
                    except Exception:
                        pass
                done_ev.set()

        th = threading.Thread(target=_worker, name=f"amaterasu-{job_id}", daemon=True)
        th.start()

        deadline = time.time() + max(0.2, wait_s)
        while not done_ev.is_set() and time.time() < deadline:
            if stop_event.is_set():
                job_stop.set()
                done_ev.wait(timeout=1.5)
                return {"ok": False, "stopped": True, "job_id": job_id}
            done_ev.wait(timeout=0.1)

        if done_ev.is_set():
            out = dict(rec["result"] or {"ok": False, "error": "no_result"})
            out["resource"] = res_kind
            return out

        return {
            "ok": True,
            "status": "backgrounded",
            "job_id": job_id,
            "resource": res_kind,
            "message": f"Command exceeded {wait_s:.1f}s and was promoted to background job {job_id}. Use job_status('{job_id}') to check progress.",
        }

    def status(self, job_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not job_id:
                items = [
                    {"job_id": j["job_id"], "status": j["status"], "resource": j["resource"], "cmd": j["cmd"][:100], "elapsed_s": round((j["finished_at"] or time.time()) - j["started_at"], 1)}
                    for j in self._jobs.values()
                ]
                return {"ok": True, "jobs": items}
            j = self._jobs.get(job_id)
            if j is None:
                return {"ok": False, "error": f"Unknown job_id: {job_id}"}
            out: dict[str, Any] = {
                "ok": True,
                "job_id": job_id,
                "status": j["status"],
                "resource": j["resource"],
                "elapsed_s": round((j["finished_at"] or time.time()) - j["started_at"], 1),
            }
            if j["result"] is not None:
                out["result"] = j["result"]
            return out

    def kill(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return {"ok": False, "error": f"Unknown job_id: {job_id}"}
            j["stop_event"].set()
        j["done_event"].wait(timeout=2.0)
        return {"ok": True, "job_id": job_id, "status": j["status"]}

    def stop_all(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for j in jobs:
            if j["status"] == "running":
                j["stop_event"].set()

    def active_summary(self) -> list[str]:
        with self._lock:
            return [
                f"{j['job_id']}({j['status']},{j['resource']},{round((j['finished_at'] or time.time()) - j['started_at'], 1)}s): {j['cmd'][:60]}"
                for j in self._jobs.values()
                if j["status"] == "running" or (j["finished_at"] and time.time() - j["finished_at"] < 30.0)
            ]

def fast_search_files(base: Path, ws_root: Path, pattern: str, max_matches: int = 60) -> dict[str, Any]:
    """Uses ripgrep (rg --json) when installed, falling back to Python os.walk."""
    rg = shutil.which("rg")
    if rg:
        try:
            cmd = [
                rg, "--json", "--ignore-case", "--max-filesize", "1M",
                "--glob", "!.git/*", "--glob", "!__pycache__/*", "--glob", "!node_modules/*", "--glob", "!workspace/*",
                "-e", pattern, str(base),
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8.0)
            matches: list[dict[str, Any]] = []
            for line in p.stdout.splitlines():
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("type") != "match":
                    continue
                d = obj["data"]
                fp = Path(d["path"]["text"]).resolve()
                try:
                    rel = fp.relative_to(ws_root.resolve()).as_posix()
                except Exception:
                    rel = fp.name
                matches.append({"path": rel, "line": int(d["line_number"]), "text": d["lines"]["text"].rstrip("\r\n")[:200]})
                if len(matches) >= max_matches:
                    return {"ok": True, "engine": "rg", "matches": matches, "truncated": True}
            return {"ok": True, "engine": "rg", "matches": matches, "truncated": False}
        except Exception:
            pass

    rx = re.compile(pattern, re.I)
    matches = []
    ws_res = ws_root.resolve()
    for root_p, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules", "workspace")]
        for fn in files:
            fp = Path(root_p) / fn
            try:
                if fp.stat().st_size > 1_000_000:
                    continue
                for ln_no, ln in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(ln):
                        matches.append({"path": fp.resolve().relative_to(ws_res).as_posix(), "line": ln_no, "text": ln[:200]})
                        if len(matches) >= max_matches:
                            return {"ok": True, "engine": "python", "matches": matches, "truncated": True}
            except Exception:
                continue
    return {"ok": True, "engine": "python", "matches": matches, "truncated": False}

def compile_3layer_messages(
    messages: list[dict[str, str]],
    step: int,
    max_steps: int,
    tainted: bool,
    bg_summary: list[str],
    plan_summary: str = "",
) -> list[dict[str, str]]:
    """Preserves Layer 1 (Immutable System) & Layer 2 (Session Prefix) intact; injects Layer 3 <harness_state> ONLY at latest tail."""
    out: list[dict[str, str]] = []
    for m in messages:
        c = _STATE_BLOCK_RX.sub("", str(m.get("content") or ""))
        out.append({"role": m["role"], "content": c})
    if out and out[-1]["role"] == "user":
        parts = [f"step={step}/{max_steps}", f"tainted={str(tainted).lower()}"]
        if plan_summary:
            parts.append(f"plan={plan_summary}")
        if bg_summary:
            parts.append("bg_jobs=" + "; ".join(bg_summary[:4]))
        out[-1]["content"] = f"{out[-1]['content']}\n\n<harness_state>{' | '.join(parts)}</harness_state>"
    return out

def trigger_prewarm_async(
    core_url: str,
    messages: list[dict[str, str]],
    capabilities: set[str] | frozenset[str] | None = None,
) -> None:
    """Non-blocking /v1/chat/prewarm during tool I/O wait to hide TTFT."""
    if not core_url:
        return
    if capabilities is not None and "prewarm" not in capabilities:
        return

    def _run() -> None:
        try:
            body = json.dumps({"messages": messages}, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(f"{core_url.rstrip('/')}/v1/chat/prewarm", data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=3.0):
                pass
        except Exception:
            pass

    threading.Thread(target=_run, name="amaterasu-prewarm", daemon=True).start()
