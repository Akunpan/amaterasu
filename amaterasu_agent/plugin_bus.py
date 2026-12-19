# -*- coding: utf-8 -*-
"""AMATERASU Plugin Bus & Hot-Reload Profile Manager (dsh Cordis-inspired contract/provider separation)."""
from __future__ import annotations

import json, threading, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "coding": {
        "enabled_categories": ["fs", "code", "shell", "git", "web", "jobs", "mcp", "plugin"],
        "bg_after_s": 5.0,
        "web_mode": "hedged",
        "prewarm": True,
        "approval_policy": "confirm_destructive",
    },
    "research": {
        "enabled_categories": ["fs", "code", "web", "jobs", "mcp", "plugin"],
        "bg_after_s": 5.0,
        "web_mode": "fused",
        "prewarm": True,
        "approval_policy": "confirm_destructive",
    },
    "headless": {
        "enabled_categories": ["fs", "code", "shell", "git", "jobs", "plugin"],
        "bg_after_s": 5.0,
        "web_mode": "hedged",
        "prewarm": True,
        "approval_policy": "auto",
    },
    "minimal": {
        "enabled_categories": ["fs", "code", "shell"],
        "enabled_tools": ["read_outline", "read_file", "patch_file", "write_file", "search_files", "run_command", "run_ptc"],
        "bg_after_s": 5.0,
        "web_mode": "hedged",
        "prewarm": False,
        "compact_prompt": True,
        "approval_policy": "confirm_destructive",
    },
    "desktop": {
        "enabled_categories": ["fs", "code", "shell", "desktop", "plugin"],
        "bg_after_s": 5.0,
        "web_mode": "hedged",
        "prewarm": True,
        "approval_policy": "confirm_destructive",
    },
}

@dataclass(frozen=True)
class ToolContract:
    name: str
    category: str
    signature: str
    readonly: bool = False
    description: str = ""

MiddlewareFn = Callable[[str, dict[str, Any], dict[str, Any], Callable[[], Any]], Any]

class PluginBus:
    """Separates immutable ToolContracts from swappable provider handlers + middleware chain."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contracts: dict[str, ToolContract] = {}
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._middlewares: list[MiddlewareFn] = []

    def register(self, contract: ToolContract, handler: Callable[..., Any]) -> None:
        with self._lock:
            self._contracts[contract.name] = contract
            self._handlers[contract.name] = handler

    def unregister(self, name: str) -> bool:
        with self._lock:
            c = self._contracts.pop(name, None)
            self._handlers.pop(name, None)
            return c is not None

    def use(self, mw: MiddlewareFn) -> None:
        with self._lock:
            self._middlewares.append(mw)

    def remove_middleware(self, mw: MiddlewareFn) -> bool:
        with self._lock:
            try:
                self._middlewares.remove(mw)
                return True
            except ValueError:
                return False

    def is_readonly(self, name: str) -> bool:
        c = self._contracts.get(name)
        return bool(c and c.readonly)

    def list_contracts(
        self,
        enabled_categories: set[str] | None = None,
        enabled_tools: set[str] | None = None,
    ) -> list[ToolContract]:
        with self._lock:
            items = list(self._contracts.values())
        if enabled_tools is not None:
            items = [c for c in items if c.name in enabled_tools]
        elif enabled_categories is not None:
            items = [c for c in items if c.category in enabled_categories]
        items.sort(key=lambda c: c.name)
        return items

    def render_prompt_block(
        self,
        enabled_categories: set[str] | None = None,
        enabled_tools: set[str] | None = None,
        compact: bool = False,
    ) -> str:
        lines = []
        for c in self.list_contracts(enabled_categories, enabled_tools=enabled_tools):
            desc = f" [{c.description}]" if (c.description and not compact) else ""
            lines.append(f"- {c.signature}{desc}")
        return "\n".join(lines)

    def dispatch(self, name: str, args: dict[str, Any], ctx: dict[str, Any]) -> Any:
        with self._lock:
            handler = self._handlers.get(name)
            mws = list(self._middlewares)
        if handler is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}, None

        def _call_idx(i: int) -> Any:
            if i >= len(mws):
                return handler(args, ctx)
            return mws[i](name, args, ctx, lambda: _call_idx(i + 1))

        return _call_idx(0)

class HarnessProfileManager:
    """Hot-reloads workspace/userdata/agent/harness_profile.json by mtime without gateway restart."""

    def __init__(self, profile_path: Path | None = None) -> None:
        self.path = profile_path
        self._lock = threading.Lock()
        self._mtime = -1.0
        self._data: dict[str, Any] = {"active": "coding", "profiles": dict(DEFAULT_PROFILES)}

    def _reload_if_changed(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            mt = self.path.stat().st_mtime
            if mt == self._mtime:
                return
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_PROFILES)
            for k, v in (raw.get("profiles") or {}).items():
                if isinstance(v, dict):
                    base = dict(merged.get(k, DEFAULT_PROFILES["coding"]))
                    base.update(v)
                    merged[k] = base
            self._data = {"active": str(raw.get("active") or "coding"), "profiles": merged}
            self._mtime = mt
        except Exception:
            pass

    def get_profile(self, name: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._reload_if_changed()
            pname = name or self._data.get("active") or "coding"
            prof = dict(self._data["profiles"].get(pname, DEFAULT_PROFILES["coding"]))
            prof["name"] = pname
            return prof

    def list_profiles(self) -> dict[str, Any]:
        with self._lock:
            self._reload_if_changed()
            return {
                "active": str(self._data.get("active") or "coding"),
                "profiles": {k: dict(v) for k, v in self._data["profiles"].items()},
            }

    def set_profile(self, active: str | None = None, updates: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._reload_if_changed()
            if active:
                act = str(active).strip()
                if act not in self._data["profiles"]:
                    self._data["profiles"][act] = dict(DEFAULT_PROFILES["coding"])
                self._data["active"] = act
            cur_name = str(self._data.get("active") or "coding")
            if isinstance(updates, dict) and updates:
                base = dict(self._data["profiles"].get(cur_name, DEFAULT_PROFILES["coding"]))
                base.update(updates)
                self._data["profiles"][cur_name] = base
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
                self._mtime = self.path.stat().st_mtime
            prof = dict(self._data["profiles"].get(cur_name, DEFAULT_PROFILES["coding"]))
            prof["name"] = cur_name
            return prof
