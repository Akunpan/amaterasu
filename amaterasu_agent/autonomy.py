# -*- coding: utf-8 -*-
"""AMATERASU Phase 3 Autonomy: EffortEscalator, ToolWatchdog (LoopWatch), ApprovalMiddleware (Cockpit gate), and Fork-and-Verify helpers."""
from __future__ import annotations

import difflib, hashlib, re
from typing import Any, Callable

_VOLATILE_RX = re.compile(r"(?:0x[0-9a-fA-F]+|\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?\b|\bline \d+\b|\b\d+\.\d+s\b)")
_DESTRUCTIVE_CMD_RX = re.compile(
    r"(?:^|[;&|]\s*)(?:rm\s+-rf|rmdir\s+/s|del\s+/s|remove-item\s+.*-recurse|git\s+reset\s+--hard|git\s+push\s+.*--force|git\s+clean\s+-fd|format\s+[a-z]:)",
    re.I,
)
_TEST_SKIP_RX = re.compile(r"(?:@unittest\.skip|@pytest\.mark\.skip|pytest\.skip\(|self\.skipTest\()", re.I)
_DANGEROUS_HOTKEYS = frozenset({"alt+f4", "win+r", "win+l", "ctrl+alt+del", "ctrl+alt+delete", "ctrl+shift+esc"})

def normalize_error_hash(text: str) -> str:
    norm = _VOLATILE_RX.sub("<X>", (text or "").strip()[-1500:])
    norm = re.sub(r"\s+", " ", norm)
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]

def diff_line_count(old_txt: str, new_txt: str) -> int:
    ud = difflib.unified_diff(old_txt.splitlines(), new_txt.splitlines(), n=0)
    return sum(1 for l in ud if (l.startswith("+") and not l.startswith("+++")) or (l.startswith("-") and not l.startswith("---")))

def is_test_weakening(old_txt: str, new_txt: str, path: str = "") -> bool:
    """Reject candidate patches that add skip decorators or strip assertions from test files."""
    if _TEST_SKIP_RX.search(new_txt) and not _TEST_SKIP_RX.search(old_txt):
        return True
    low = (path or "").lower()
    if "test" in low:
        old_asserts = len(re.findall(r"\bassert\b|self\.assert", old_txt))
        new_asserts = len(re.findall(r"\bassert\b|self\.assert", new_txt))
        if old_asserts >= 2 and new_asserts < old_asserts:
            return True
    return False

class EffortEscalator:
    """Hysteresis 3-state compute effort controller: off -> low -> high."""

    def __init__(self, initial: str = "low") -> None:
        self.effort = initial if initial in ("off", "low", "high") else "low"
        self.consec_failures = 0

    def next_effort(self, step: int, last_tools: list[str], watchdog_tripped: bool = False) -> str:
        if watchdog_tripped or self.consec_failures >= 2:
            self.effort = "high"
            return self.effort
        if step == 1:
            self.effort = "low"
            return self.effort
        if last_tools and all(t in ("list_dir", "search_files", "read_outline", "read_file", "git_status", "git_diff", "web_search", "web_fetch", "web_fetch_batch", "web_read", "job_status") for t in last_tools):
            self.effort = "off"
            return self.effort
        if any(t in ("write_file", "patch_file") for t in last_tools):
            self.effort = "low"
            return self.effort
        return self.effort

    def record_outcome(self, tool: str, ok: bool) -> None:
        if tool == "run_command":
            if ok:
                self.consec_failures = 0
                self.effort = "off"
            else:
                self.consec_failures += 1
                if self.consec_failures >= 2:
                    self.effort = "high"
        elif tool in ("write_file", "patch_file") and not ok:
            self.consec_failures += 1

class ToolWatchdog:
    """Harness-level LoopWatch detecting repeated patch failures, identical error hashes, and duplicate searches."""

    def __init__(self) -> None:
        self._patch_fails: dict[str, int] = {}
        self._last_err_hash: str | None = None
        self._same_err_streak = 0
        self._seen_searches: set[str] = set()

    def observe(self, tool: str, args: dict[str, Any], res: dict[str, Any]) -> dict[str, Any] | None:
        if tool == "patch_file":
            p = str(args.get("path") or "")
            if not res.get("ok"):
                self._patch_fails[p] = self._patch_fails.get(p, 0) + 1
                if self._patch_fails[p] >= 2:
                    return {
                        "action": "inject_hint",
                        "reason": "repeated_patch_failure",
                        "hint": f"patch_file on '{p}' failed {self._patch_fails[p]} times. Re-read the exact lines with read_file or use write_file.",
                    }
            else:
                self._patch_fails.pop(p, None)

        if tool == "run_command" and not res.get("ok") and res.get("status") != "backgrounded":
            err_txt = str(res.get("stderr") or "") + "\n" + str(res.get("stdout") or "") + "\n" + str(res.get("error") or "")
            h = normalize_error_hash(err_txt)
            if h == self._last_err_hash:
                self._same_err_streak += 1
                if self._same_err_streak >= 2:
                    return {
                        "action": "escalate_fork",
                        "reason": "identical_error_streak",
                        "hint": "The exact same command error repeated twice. Stop repeating the same edit; form a new root-cause hypothesis.",
                    }
            else:
                self._last_err_hash = h
                self._same_err_streak = 1

        if tool == "web_search":
            q = re.sub(r"\s+", " ", str(args.get("query") or "").strip().lower())
            if q and q in self._seen_searches:
                return {
                    "action": "inject_hint",
                    "reason": "duplicate_web_search",
                    "hint": f"You already searched '{q}'. Use different keywords or read one of the previously returned URLs with web_fetch.",
                }
            if q:
                self._seen_searches.add(q)
        return None

def make_approval_middleware(
    policy: str = "confirm_destructive",
    approval_cb: Callable[[dict[str, Any]], bool] | None = None,
):
    """PluginBus middleware enforcing auto | confirm_destructive | strict approval policy (Cockpit PWA ready)."""
    pol = (policy or "confirm_destructive").strip().lower()

    def _mw(name: str, args: dict[str, Any], ctx: dict[str, Any], nxt: Callable[[], Any]) -> Any:
        if pol == "auto":
            return nxt()
        needs_approval = False
        reason = ""
        if name == "run_command":
            cmd = str(args.get("cmd") or "")
            if _DESTRUCTIVE_CMD_RX.search(cmd):
                needs_approval, reason = True, "destructive_command"
            elif pol == "strict":
                needs_approval, reason = True, "strict_shell_policy"
        elif name == "desktop_hotkey":
            raw_k = args.get("keys")
            norm_k = "+".join(sorted(str(x).strip().lower() for x in (raw_k if isinstance(raw_k, list) else str(raw_k or "").replace("-", "+").split("+")) if str(x).strip()))
            raw_joined = "+".join(str(x).strip().lower() for x in (raw_k if isinstance(raw_k, list) else str(raw_k or "").replace("-", "+").split("+")) if str(x).strip())
            if raw_joined in _DANGEROUS_HOTKEYS or norm_k in _DANGEROUS_HOTKEYS:
                needs_approval, reason = True, "dangerous_desktop_hotkey"
            elif pol == "strict":
                needs_approval, reason = True, "strict_desktop_policy"
        elif pol == "strict" and name in ("write_file", "patch_file", "desktop_move", "desktop_click", "desktop_type", "desktop_scroll", "desktop_focus"):
            needs_approval, reason = True, "strict_write_policy"

        if needs_approval:
            req = {"tool": name, "args": args, "reason": reason, "tainted": bool(ctx.get("tainted"))}
            if approval_cb is not None:
                if not approval_cb(req):
                    return {"ok": False, "error": f"Denied by Cockpit approval gate ({reason})", "approval_denied": True}, None
            else:
                return {"ok": False, "error": f"Approval required ({reason}); blocked under policy='{pol}'", "approval_required": True, "approval_request": req}, None
        return nxt()

    return _mw
