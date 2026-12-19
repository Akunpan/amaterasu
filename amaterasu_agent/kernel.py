# -*- coding: utf-8 -*-
"""AMATERASU Mini-Cordis Plugin Kernel: Reversible effects, mtime hot-reload, and Creator Mode."""
from __future__ import annotations

import ast
import importlib.util
import re
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable

from .plugin_bus import MiddlewareFn, PluginBus, ToolContract

_SAFE_PLUGIN_NAME_RX = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,47}$")


class PluginContext:
    """Cordis-inspired scoped context tracking reversible effects for a single plugin."""

    def __init__(self, name: str, kernel: "PluginKernel") -> None:
        self.name = name
        self.kernel = kernel
        self.bus: PluginBus = kernel.bus
        self._cleanups: list[Callable[[], None]] = []
        self.registered_tools: list[str] = []

    def effect(self, cleanup: Callable[[], None]) -> None:
        """Register a reversible cleanup callback invoked in LIFO order on plugin unload/reload."""
        if callable(cleanup):
            self._cleanups.append(cleanup)

    def register_tool(
        self,
        name: str,
        category: str,
        signature: str,
        handler: Callable[[dict[str, Any], dict[str, Any]], Any],
        readonly: bool = False,
        description: str = "",
    ) -> None:
        """Register a tool on PluginBus with automatic unregister on dispose."""
        contract = ToolContract(name=name, category=category, signature=signature, readonly=readonly, description=description)

        def _wrapped(args: dict[str, Any], ctx: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
            res = handler(args, ctx)
            if isinstance(res, tuple) and len(res) == 2:
                return res
            if isinstance(res, dict):
                res.setdefault("ok", "error" not in res)
                return res, None
            return {"ok": True, "result": res}, None

        self.bus.register(contract, _wrapped)
        self.registered_tools.append(name)
        self.effect(lambda _n=name: self.bus.unregister(_n))

    def use_middleware(self, mw: MiddlewareFn) -> None:
        """Attach a PluginBus middleware with automatic removal on dispose."""
        self.bus.use(mw)
        self.effect(lambda _m=mw: self.bus.remove_middleware(_m))

    def add_prompt_section(self, text: str) -> None:
        """Contribute a prompt snippet that is automatically removed when the plugin unloads."""
        sec_id = f"{self.name}:{len(self._cleanups)}"
        self.kernel._set_prompt_section(sec_id, str(text))
        self.effect(lambda _k=sec_id: self.kernel._del_prompt_section(_k))

    def dispose(self) -> int:
        """Unwind all registered effects in LIFO order."""
        cnt = 0
        while self._cleanups:
            fn = self._cleanups.pop()
            with suppress(Exception):
                fn()
                cnt += 1
        self.registered_tools.clear()
        return cnt


class PluginKernel:
    """Zero-dependency hot-reloading plugin runtime supporting Creator Mode."""

    def __init__(self, bus: PluginBus, plugins_dir: Path) -> None:
        self.bus = bus
        self.plugins_dir = Path(plugins_dir).resolve()
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._loaded: dict[str, dict[str, Any]] = {}  # name -> {"path", "mtime", "ctx", "loaded_at"}
        self._errors: dict[str, str] = {}
        self._prompt_sections: dict[str, str] = {}

    def _set_prompt_section(self, key: str, text: str) -> None:
        with self._lock:
            self._prompt_sections[key] = text

    def _del_prompt_section(self, key: str) -> None:
        with self._lock:
            self._prompt_sections.pop(key, None)

    def render_prompt_extras(self) -> str:
        with self._lock:
            parts = [v.strip() for _, v in sorted(self._prompt_sections.items()) if v.strip()]
        return "\n\n".join(parts)

    def sync(self) -> dict[str, Any]:
        """Scan plugins_dir by mtime: load new, reload modified, unload deleted plugins."""
        loaded_now, reloaded, unloaded = [], [], []
        disk_files: dict[str, Path] = {}
        if self.plugins_dir.exists():
            for fp in sorted(self.plugins_dir.glob("*.py")):
                if fp.name.startswith("_"):
                    continue
                disk_files[fp.stem] = fp

        with self._lock:
            existing = {k: v["mtime"] for k, v in self._loaded.items()}

        for name in list(existing.keys()):
            if name not in disk_files:
                self.unload_plugin(name)
                unloaded.append(name)

        for name, fp in disk_files.items():
            try:
                mt = fp.stat().st_mtime
            except OSError:
                continue
            if name not in existing:
                if self.load_plugin(fp).get("ok"):
                    loaded_now.append(name)
            elif mt != existing[name]:
                if self.load_plugin(fp).get("ok"):
                    reloaded.append(name)

        return {"ok": True, "loaded": loaded_now, "reloaded": reloaded, "unloaded": unloaded, "errors": dict(self._errors)}

    def load_plugin(self, path: Path) -> dict[str, Any]:
        fp = Path(path).resolve()
        name = fp.stem
        if not fp.is_file():
            return {"ok": False, "error": f"Plugin file not found: {fp}"}
        self.unload_plugin(name)
        ctx = PluginContext(name, self)
        try:
            spec = importlib.util.spec_from_file_location(f"amaterasu_user_plugin_{name}_{int(time.time()*1000)}", fp)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load spec for {fp}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            setup_fn = getattr(mod, "setup", None)
            if not callable(setup_fn):
                raise ValueError(f"Plugin '{name}' must define setup(ctx)")
            setup_fn(ctx)
            mt = fp.stat().st_mtime
            with self._lock:
                self._loaded[name] = {"path": str(fp), "mtime": mt, "ctx": ctx, "loaded_at": time.time()}
                self._errors.pop(name, None)
            return {"ok": True, "name": name, "tools": list(ctx.registered_tools)}
        except Exception as exc:
            ctx.dispose()
            with self._lock:
                self._errors[name] = str(exc)
            return {"ok": False, "name": name, "error": str(exc)}

    def unload_plugin(self, name: str, delete_file: bool = False) -> dict[str, Any]:
        key = str(name or "").strip()
        with self._lock:
            rec = self._loaded.pop(key, None)
            self._errors.pop(key, None)
        disposed = rec["ctx"].dispose() if rec is not None else 0
        deleted = False
        if delete_file:
            fp = self.plugins_dir / f"{key}.py"
            if fp.is_file():
                with suppress(Exception):
                    fp.unlink()
                    deleted = True
        return {"ok": rec is not None or deleted, "name": key, "effects_disposed": disposed, "deleted": deleted}

    def create_plugin(self, name: str, code: str) -> dict[str, Any]:
        """Creator Mode: validate, write, and hot-load a new Python plugin on the fly."""
        pname = str(name or "").strip()
        if not _SAFE_PLUGIN_NAME_RX.match(pname):
            return {"ok": False, "error": "Plugin name must match ^[a-zA-Z][a-zA-Z0-9_-]{0,47}$"}
        src = str(code or "").strip()
        if not src:
            return {"ok": False, "error": "Plugin code is required"}
        try:
            tree = ast.parse(src, filename=f"{pname}.py")
        except SyntaxError as exc:
            return {"ok": False, "error": f"SyntaxError line {exc.lineno}: {exc.msg}"}
        has_setup = any(isinstance(n, ast.FunctionDef) and n.name == "setup" for n in tree.body)
        if not has_setup:
            return {"ok": False, "error": "Plugin code must define a top-level `def setup(ctx):` function"}
        fp = self.plugins_dir / f"{pname}.py"
        prev = fp.read_text(encoding="utf-8", errors="replace") if fp.exists() else None
        fp.write_text(src + "\n", encoding="utf-8")
        res = self.load_plugin(fp)
        if not res.get("ok"):
            if prev is not None:
                fp.write_text(prev, encoding="utf-8")
                self.load_plugin(fp)
            else:
                with suppress(Exception):
                    fp.unlink()
            return res
        res["path"] = str(fp)
        return res

    def list_plugins(self) -> dict[str, Any]:
        self.sync()
        with self._lock:
            items = [
                {
                    "name": k,
                    "path": v["path"],
                    "tools": list(v["ctx"].registered_tools),
                    "loaded_at": v["loaded_at"],
                }
                for k, v in sorted(self._loaded.items())
            ]
            errs = dict(self._errors)
        return {"ok": True, "plugins_dir": str(self.plugins_dir), "plugins": items, "errors": errs}
