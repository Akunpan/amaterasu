# -*- coding: utf-8 -*-
"""AMATERASU Lightweight Zero-Dependency Coding CLI / REPL (dsh-class, <50ms startup)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .harness import CodingHarness
from .resident import GpuScheduler
from .sandbox_mgr import SandboxManager

_ANSI = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, txt: str) -> str:
    return f"\033[{code}m{txt}\033[0m" if _ANSI else txt


def _enable_win_vt() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(h, ctypes.byref(mode)):
            k32.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:
        pass


def auto_detect_core_url(explicit: str | None = None) -> str:
    if explicit:
        return explicit.rstrip("/")
    env_u = os.environ.get("AMATERASU_CORE_URL") or os.environ.get("LOCAL_LLM_BASE_URL")
    if env_u:
        return env_u.rstrip("/").removesuffix("/v1")
    for port in (18501, 8044, 18500, 8080):
        u = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{u}/v1/models", timeout=0.35) as r:
                if r.status == 200:
                    return u
        except Exception:
            continue
    return "http://127.0.0.1:18501"


class _DirectWorkspaceSandbox(SandboxManager):
    """Thin SandboxManager adapter binding sb_cli directly to the user's active working directory."""

    def __init__(self, state_dir: Path, work_root: Path) -> None:
        super().__init__(state_dir, host_allowlist=[work_root])
        self._work_root = work_root.resolve()

    def workspace_dir(self, sb_id: str) -> Path:
        if sb_id == "sb_cli":
            return self._work_root
        return super().workspace_dir(sb_id)

    def get_sandbox(self, sb_id: str) -> dict[str, Any]:
        if sb_id == "sb_cli":
            return {"id": "sb_cli", "label": self._work_root.name, "tier": "native_jail", "workspace": str(self._work_root)}
        return super().get_sandbox(sb_id)


class HarnessCLI:
    """Interactive & one-shot terminal coding harness backed by CodingHarness."""

    def __init__(
        self,
        core_url: str,
        workdir: Path,
        state_dir: Path | None = None,
        session_id: str | None = None,
        profile: str | None = None,
        show_think: bool = True,
        auto_approve: bool = False,
    ) -> None:
        self.core_url = core_url.rstrip("/")
        self.workdir = workdir.resolve()
        self.state_dir = (state_dir or (self.workdir / "workspace" / "userdata" / "agent")).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.sb_id = "sb_cli"
        self.session_id = session_id or f"cli_{uuid.uuid4().hex[:6]}"
        self.show_think = show_think
        self.auto_approve = auto_approve
        self.last_task_id: str | None = None

        self.sandbox_mgr = _DirectWorkspaceSandbox(self.state_dir, self.workdir)
        self._mcp_hub: Any = None
        self._memory_tiers: Any = None
        self.harness = CodingHarness(
            self.sandbox_mgr,
            self.core_url,
            GpuScheduler(),
            approval_cb=self._prompt_approval,
        )
        if profile:
            self.harness.profiles.set_profile(active=profile)

    @property
    def mcp_hub(self) -> Any:
        if self._mcp_hub is None:
            from .mcp_hub import McpHub
            self._mcp_hub = McpHub(self.workdir, self.state_dir)
            self.harness.mcp_hub = self._mcp_hub
        return self._mcp_hub

    @property
    def memory_tiers(self) -> Any:
        if self._memory_tiers is None:
            from .memory_tiers import MemoryTierCoordinator
            self._memory_tiers = MemoryTierCoordinator(self.sandbox_mgr)
            self.harness.memory_tiers = self._memory_tiers
        return self._memory_tiers

    def close(self) -> None:
        if self._memory_tiers is not None:
            self._memory_tiers.close()

    def _prompt_approval(self, req: dict[str, Any]) -> bool:
        if self.auto_approve:
            return True
        tool = req.get("tool", "")
        reason = req.get("reason", "")
        args_s = json.dumps(req.get("args") or {}, ensure_ascii=False)[:180]
        print(_c("33;1", f"\n[APPROVAL REQUIRED] {tool} ({reason}): {args_s}"))
        try:
            ans = input(_c("33", "Approve? [y]es / [n]o / [a]uto-approve session: ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if ans == "a":
            self.auto_approve = True
            return True
        return ans in ("y", "yes")

    def handle_slash_command(self, line: str) -> tuple[bool, str]:
        """Execute a /slash command; returns (should_exit, output_text)."""
        parts = line.strip().split()
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit", "/q"):
            return True, "Bye."
        if cmd == "/help":
            return False, (
                "Commands: /diff  /rollback  /fork [seq]  /rewind <seq>  /branches [id]  "
                "/plugins  /clip [text]  /compact  /clear  /profile [name]  /think  /status  /exit"
            )
        if cmd == "/diff":
            if not self.last_task_id:
                return False, "No task executed yet."
            d = self.harness.get_diff(self.sb_id, self.last_task_id)
            files = d.get("files") or []
            if not files:
                return False, f"No file changes in {self.last_task_id}."
            out = [f"=== Diff ({self.last_task_id}) ==="]
            for f in files:
                out.append(f"--- {f['path']} (+{f['added']}/-{f['removed']})")
                out.append(f["diff"][:4000])
            return False, "\n".join(out)
        if cmd == "/rollback":
            if not self.last_task_id:
                return False, "No task to rollback."
            r = self.harness.rollback(self.sb_id, self.last_task_id)
            return False, f"Rolled back {r.get('restored_files', 0)} file(s) from {self.last_task_id}."
        if cmd == "/compact":
            r = self.harness.compact_session(self.sb_id, self.session_id)
            return False, f"Compact: {r['before_messages']}->{r['after_messages']} msgs ({r['before_chars']}->{r['after_chars']} chars)."
        if cmd == "/clear":
            self.harness.clear_session(self.sb_id, self.session_id)
            self.session_id = f"cli_{uuid.uuid4().hex[:6]}"
            return False, f"Started fresh session: {self.session_id}"
        if cmd == "/fork":
            seq = int(arg) if arg.isdigit() else None
            r = self.harness.fork_session(self.sb_id, self.session_id, up_to_seq=seq)
            if not r.get("ok"):
                return False, f"Fork failed: {r.get('error')}"
            self.session_id = r["session_id"]
            return False, f"Forked -> {self.session_id} (from seq={r['parent_seq']}, {r['messages']} msgs)"
        if cmd == "/rewind":
            if not arg.isdigit():
                evs = self.harness.event_store.read_events(self.sb_id, self.session_id)
                return False, f"Usage: /rewind <seq> (current events: 1..{len(evs)})"
            r = self.harness.rewind_session(self.sb_id, self.session_id, int(arg))
            if not r.get("ok"):
                return False, f"Rewind failed: {r.get('error')}"
            return False, f"Rewound {self.session_id} to seq={r['rewound_to_seq']} ({r['messages']} msgs)."
        if cmd == "/branches":
            if arg:
                self.session_id = arg
                msgs = self.harness.get_session_messages(self.sb_id, self.session_id)
                return False, f"Switched session -> {self.session_id} ({len(msgs)} msgs)"
            slist = self.harness.list_sessions(self.sb_id)
            if not slist:
                return False, "No recorded session branches yet."
            lines = [f"{'*' if s['session_id'] == self.session_id else ' '} {s['session_id']}  msgs={s['messages']}  events={s['events']}" + (f"  (from {s['parent']})" if s.get("parent") else "") for s in slist[:15]]
            return False, "\n".join(lines)
        if cmd == "/plugins":
            pinfo = self.harness.kernel.list_plugins()
            plist = pinfo.get("plugins") or []
            if not plist:
                return False, f"No user plugins loaded ({pinfo['plugins_dir']})."
            return False, "\n".join(f"- {p['name']}: tools={p['tools']}" for p in plist)
        if cmd == "/clip":
            rest = line.strip()[5:].strip()
            if rest:
                r = self.harness.desktop_ctl.clipboard_set(rest)
                return False, f"Clipboard set ({r.get('chars', 0)} chars)." if r.get("ok") else f"Error: {r.get('error')}"
            r = self.harness.desktop_ctl.clipboard_get(max_chars=500)
            return False, f"Clipboard ({r.get('chars', 0)} chars):\n{r.get('text', '')}" if r.get("ok") else f"Error: {r.get('error')}"
        if cmd == "/profile":
            if arg:
                p = self.harness.profiles.set_profile(active=arg)
                return False, f"Active profile -> {p['name']} (policy={p.get('approval_policy')})"
            p = self.harness.profiles.get_profile()
            return False, f"Profile: {p['name']} | policy={p.get('approval_policy')} | cats={p.get('enabled_categories')}"
        if cmd == "/think":
            self.show_think = not self.show_think
            return False, f"Think stream: {'ON' if self.show_think else 'OFF'}"
        if cmd == "/status":
            caps = self.harness.probe_capabilities(force=True)
            msgs = self.harness.get_session_messages(self.sb_id, self.session_id)
            return False, (
                f"Core: {self.core_url} | Model: {caps['model_id']} | Probed: {caps['probed']}\n"
                f"Capabilities: {sorted(caps['capabilities'])}\n"
                f"Session: {self.session_id} ({len(msgs)} msgs) | Workdir: {self.workdir}"
            )
        return False, f"Unknown command: {cmd} (try /help)"

    def run_prompt(self, prompt: str, max_steps: int = 20) -> dict[str, Any]:
        in_stream = {"kind": None}

        def _end_stream() -> None:
            if in_stream["kind"] is not None:
                sys.stdout.write("\n")
                sys.stdout.flush()
                in_stream["kind"] = None

        def _emit(ev: str, data: dict[str, Any]) -> None:
            if ev == "think_delta":
                if not self.show_think:
                    return
                if in_stream["kind"] != "think":
                    _end_stream()
                    sys.stdout.write(_c("90", "[think] "))
                    in_stream["kind"] = "think"
                sys.stdout.write(_c("90", data.get("delta", "")))
                sys.stdout.flush()
                return
            if ev == "text_delta":
                if in_stream["kind"] != "text":
                    _end_stream()
                    in_stream["kind"] = "text"
                sys.stdout.write(data.get("delta", ""))
                sys.stdout.flush()
                return
            _end_stream()
            if ev == "tool_call":
                args_s = json.dumps(data.get("args") or {}, ensure_ascii=False)
                if len(args_s) > 100:
                    args_s = args_s[:97] + "..."
                print(_c("36", f"  ▸ [{data.get('step')}] {data.get('tool')}({args_s})"))
            elif ev == "file_diff":
                print(_c("32", f"  ✎ {data.get('path')} (+{data.get('added', 0)}/-{data.get('removed', 0)})"))
            elif ev == "tool_result" and data.get("tool") == "run_command":
                ec = data.get("exit_code", -1)
                col = "32" if ec == 0 else "31"
                print(_c(col, f"  ↳ exit={ec} ({data.get('duration_ms', 0):.0f}ms) {data.get('summary', '')}"))
            elif ev == "fork_retry":
                print(_c("35;1", f"  ⚡ 4x FORK recovered (branch={data.get('winner_branch')}, {data.get('eff_tok_s', 0):.1f} tok/s)"))
            elif ev == "verify_nudge":
                print(_c("33", "  ⚑ Verifying edited code before finish..."))
            elif ev == "plan_updated":
                icons = {"done": "✓", "in_progress": "▶", "failed": "✗", "skipped": "–", "pending": "○"}
                for s in (data.get("steps") or []):
                    ic = icons.get(s.get("status", "pending"), "○")
                    col = "32" if ic == "✓" else ("36" if ic == "▶" else "90")
                    print(_c(col, f"  {ic} {s.get('title', '')}"))
            elif ev == "subtask_started":
                print(_c("36", f"  ↳ [subagent/{data.get('mode')}] {data.get('task', '')[:90]}"))
            elif ev == "subtask_done":
                print(_c("90", f"  ↳ [subagent done] steps={data.get('steps')} changed={len(data.get('files_changed') or [])}"))
            elif ev == "session_compacted":
                print(_c("90", f"  ⟳ Session auto-compacted ({data.get('before_chars')}->{data.get('after_chars')} chars)"))
            elif ev == "task_done":
                ch = data.get("files_changed") or []
                print(_c("90", f"── done: steps={data.get('steps')} | changed={len(ch)} | task={data.get('task_id')} ──"))
            elif ev == "task_error":
                print(_c("31;1", f"[error] {data.get('error')}"))

        try:
            meta = self.harness.run_task(
                self.sb_id,
                prompt,
                _emit,
                workdir=".",
                max_steps=max_steps,
                session_id=self.session_id,
            )
            self.last_task_id = meta.get("task_id")
            return meta
        except KeyboardInterrupt:
            self.harness.stop_task(self.sb_id)
            _end_stream()
            print(_c("33", "\n[interrupted]"))
            return {"status": "stopped"}

    def repl(self, max_steps: int = 20) -> int:
        caps = self.harness.probe_capabilities(force=True)
        print(_c("36;1", f"AMATERASU Code Harness  ({caps['model_id']} @ {self.core_url})"))
        print(_c("90", f"workdir={self.workdir} | session={self.session_id} | /help for commands"))
        while True:
            try:
                line = input(_c("32;1", "\namaterasu> ")).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line.startswith("/"):
                should_exit, msg = self.handle_slash_command(line)
                if msg:
                    print(msg)
                if should_exit:
                    return 0
                continue
            self.run_prompt(line, max_steps=max_steps)


def main(argv: list[str] | None = None) -> int:
    _enable_win_vt()
    ap = argparse.ArgumentParser(prog="amaterasu code", description="Lightweight local coding harness CLI")
    ap.add_argument("prompt", nargs="*", help="Optional one-shot task prompt (omit for interactive REPL)")
    ap.add_argument("--url", default=None, help="Core or Gateway base URL (auto-detected if omitted)")
    ap.add_argument("--workdir", default=".", help="Target project directory")
    ap.add_argument("--session", default=None, help="Resume or name a persistent harness session")
    ap.add_argument("--profile", default=None, choices=("coding", "research", "headless", "minimal", "desktop"))
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--no-think", action="store_true", help="Hide streaming <think> tokens")
    ap.add_argument("--yes", action="store_true", help="Auto-approve destructive commands in this session")
    args = ap.parse_args(argv)

    core_url = auto_detect_core_url(args.url)
    cli = HarnessCLI(
        core_url=core_url,
        workdir=Path(args.workdir),
        session_id=args.session,
        profile=args.profile,
        show_think=not args.no_think,
        auto_approve=args.yes,
    )
    if args.prompt:
        meta = cli.run_prompt(" ".join(args.prompt), max_steps=args.max_steps)
        return 0 if meta.get("status") == "completed" else 1
    return cli.repl(max_steps=args.max_steps)


if __name__ == "__main__":
    raise SystemExit(main())
