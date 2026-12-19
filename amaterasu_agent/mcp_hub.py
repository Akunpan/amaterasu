"""Progressive Disclosure MCP Hub with Built-in Workspace Tools and JSON-RPC 2.0 Stdio Client."""

from __future__ import annotations

import ast
import datetime
import json
import math
import operator
import os
import queue
import re
import subprocess
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .code_intel import read_outline
from .web_engine import WebEngine


@dataclass
class McpTool:
    server: str
    name: str
    full_name: str
    category: str
    summary: str
    input_schema: dict[str, Any]

    def describe_dict(self) -> dict[str, Any]:
        return {"full_name": self.full_name, "category": self.category, "summary": self.summary, "input_schema": self.input_schema}


def _obj_schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, **({"required": required} if required else {})}


class McpStdioClient:
    """Minimal JSON-RPC 2.0 client over stdio for local MCP servers."""

    def __init__(self, name: str, command: list[str], env: dict[str, str] | None = None, cwd: str | None = None, timeout_sec: float = 15.0) -> None:
        self.name, self.command, self.timeout_sec = name, list(command), float(timeout_sec)
        merged_env = {**os.environ, "PYTHONUTF8": os.environ.get("PYTHONUTF8", "1"), "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING", "utf-8")}
        if env:
            merged_env.update({str(k): str(v) for k, v in env.items()})
        self._proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=merged_env, cwd=cwd,
        )
        self._lock, self._write_lock, self._next_id, self._closed = threading.Lock(), threading.Lock(), 1, False
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._stderr_tail: list[str] = []
        self._reader_thread = threading.Thread(target=self._read_stdout_loop, name=f"mcp-stdout-{name}", daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr_loop, name=f"mcp-stderr-{name}", daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

    def _read_stdout_loop(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                if not (raw := line.strip()):
                    continue
                with suppress(json.JSONDecodeError):
                    msg = json.loads(raw)
                    if isinstance(msg, dict) and "id" in msg:
                        with self._lock:
                            q = self._pending.get(msg.get("id"))
                        if q is not None:
                            q.put(msg)
        except Exception:
            pass
        finally:
            with self._lock:
                for q in self._pending.values():
                    with suppress(queue.Full):
                        q.put_nowait({"error": {"code": -32000, "message": "MCP server closed"}})

    def _read_stderr_loop(self) -> None:
        assert self._proc.stderr is not None
        with suppress(Exception):
            for line in self._proc.stderr:
                if (s := line.rstrip("\r\n")):
                    self._stderr_tail = (self._stderr_tail + [s])[-20:]

    def _write_json(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if not self._closed and self._proc.stdin is not None:
            self._write_json({"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})})

    def _request(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        if self._closed or self._proc.stdin is None:
            raise RuntimeError(f"MCP client '{self.name}' is closed")
        if self._proc.poll() is not None:
            raise RuntimeError(f"MCP server '{self.name}' exited ({self._proc.returncode}): {' | '.join(self._stderr_tail[-5:])}")
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            req_id, self._next_id = self._next_id, self._next_id + 1
            self._pending[req_id] = q
        try:
            self._write_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
            msg = q.get(timeout=self.timeout_sec if timeout is None else float(timeout))
        except queue.Empty as exc:
            raise TimeoutError(f"MCP server '{self.name}' timed out on {method}") from exc
        finally:
            with self._lock:
                self._pending.pop(req_id, None)
        if msg.get("error") is not None:
            raise RuntimeError(f"MCP error from '{self.name}': {msg['error']}")
        return msg.get("result") or {}

    def initialize(self) -> dict[str, Any]:
        res = self._request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "amaterasu-agent", "version": "6.0"}})
        self._notify("notifications/initialized", {})
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        tools, cursor = [], None
        for _ in range(16):
            res = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(res.get("tools") or [])
            if not (cursor := res.get("nextCursor")):
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("tools/call", {"name": name, "arguments": arguments or {}})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(Exception):
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        if self._proc.poll() is None:
            for fn, wt in ((self._proc.terminate, 2.0), (self._proc.kill, 1.0)):
                with suppress(Exception):
                    fn()
                    self._proc.wait(timeout=wt)
                    break
        for stream in (self._proc.stdout, self._proc.stderr):
            with suppress(Exception):
                if stream is not None:
                    stream.close()


def _safe_factorial(n: Any) -> int:
    if not (0 <= (iv := int(n)) <= 170):
        raise ValueError("factorial n out of range (0..170)")
    return math.factorial(iv)


_SAFE_MATH_FUNCS: dict[str, Any] = {
    "int": int, "float": float, "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow, "factorial": _safe_factorial,
    **{k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "log", "log10", "log2", "exp", "floor", "ceil", "fabs", "gcd", "lcm", "comb", "perm")},
}
_SAFE_MATH_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def _eval_math_ast(expr: str) -> Any:
    if len(expr) > 512:
        raise ValueError("Expression too long (max 512 chars)")

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError("Only numeric constants are allowed")
        if isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.id]
            raise ValueError(f"Unknown symbol: {node.id}")
        if isinstance(node, ast.UnaryOp):
            if (fn := _UNARY_OPS.get(type(node.op))) is not None:
                return fn(ev(node.operand))
            raise ValueError("Unsupported unary operator")
        if isinstance(node, ast.BinOp):
            l, r = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(r) > 1000:
                    raise ValueError("Exponent magnitude limited to 1000")
                return l ** r
            if (fn := _BIN_OPS.get(type(node.op))) is not None:
                return fn(l, r)
            raise ValueError("Unsupported binary operator")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS or node.keywords:
                raise ValueError("Disallowed function call")
            return _SAFE_MATH_FUNCS[node.func.id](*(ev(a) for a in node.args))
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(elt) for elt in node.elts]
        raise ValueError(f"Disallowed syntax: {type(node).__name__}")

    return ev(ast.parse(expr.strip(), mode="eval"))


class BuiltinProvider:
    """Safe workspace-scoped built-in tools that need zero external setup."""

    _SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    _SKIP_EXTS = {".ama", ".amae4", ".amad", ".safetensors", ".bin", ".exe", ".dll", ".lib", ".obj", ".pdb", ".so", ".dylib", ".zip", ".tar", ".gz", ".7z", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".woff", ".woff2"}

    def __init__(self, root_dir: Path, data_dir: Path) -> None:
        self.root_dir, self.data_dir = Path(root_dir).resolve(), Path(data_dir).resolve()
        self._notes_path, self._notes_lock = self.data_dir / "notes.json", threading.Lock()
        self.web_engine = WebEngine(cache_path=self.data_dir / "web_cache.sqlite")

    def _safe_path(self, rel_path: str = ".") -> Path:
        raw = "." if rel_path is None or str(rel_path).strip() == "" else str(rel_path)
        if "\x00" in raw:
            raise ValueError("Invalid null byte in path")
        target = (self.root_dir / raw).resolve()
        try:
            target.relative_to(self.root_dir)
        except ValueError as exc:
            raise ValueError(f"Path outside allowed workspace root: {rel_path}") from exc
        return target

    def tool_defs(self) -> list[tuple[McpTool, Callable[[dict[str, Any]], Any]]]:
        specs = (
            ("list_dir", "fs", "List workspace files/directories under a relative path.", _obj_schema({"path": {"type": "string", "default": "."}, "glob": {"type": "string", "default": "*"}, "recursive": {"type": "boolean", "default": False}, "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500}}), self.fs_list_dir),
            ("read_file", "fs", "Read UTF-8 file lines with 1-based line numbers.", _obj_schema({"path": {"type": "string"}, "start_line": {"type": "integer", "default": 1, "minimum": 1}, "end_line": {"type": "integer", "default": 120, "minimum": 1}}, ["path"]), self.fs_read_file),
            ("search_text", "fs", "Search text or regex across UTF-8 workspace files.", _obj_schema({"pattern": {"type": "string"}, "path": {"type": "string", "default": "."}, "glob": {"type": "string", "default": "*"}, "regex": {"type": "boolean", "default": False}, "max_hits": {"type": "integer", "default": 30, "minimum": 1, "maximum": 200}}, ["pattern"]), self.fs_search_text),
            ("get", "notes", "Get a persistent note by key, or list all keys.", _obj_schema({"key": {"type": ["string", "null"]}}), self.notes_get),
            ("set", "notes", "Save or delete (value=null) a persistent note.", _obj_schema({"key": {"type": "string"}, "value": {}}, ["key", "value"]), self.notes_set),
            ("time_now", "sys", "Return current local ISO timestamp and weekday.", _obj_schema({}), self.sys_time_now),
            ("eval_expr", "math", "Evaluate a mathematical expression safely via AST.", _obj_schema({"expr": {"type": "string"}}, ["expr"]), self.math_eval_expr),
            ("read_outline", "code", "Return AST/CUDA/JS/Markdown outline with line ranges.", _obj_schema({"path": {"type": "string"}}, ["path"]), self.fs_read_outline),
            ("search", "web", "Hedged/Fused multi-provider fast web search.", _obj_schema({"query": {"type": "string"}, "mode": {"type": "string", "default": "hedged"}, "max_results": {"type": "integer", "default": 6}}, ["query"]), self.web_search),
            ("fetch", "web", "Fast multi-tier web fetch returning outline, content_id, and preview.", _obj_schema({"url": {"type": "string"}, "bypass_cache": {"type": "boolean", "default": False}}, ["url"]), self.web_fetch),
            ("read", "web", "Read specific sections of a fetched web page by content_id.", _obj_schema({"url": {"type": "string"}, "content_id": {"type": "string"}, "sections": {"type": "array", "items": {"type": "integer"}}, "max_chars": {"type": "integer", "default": 8000}}, ["url"]), self.web_read),
        )
        return [(McpTool("builtin", n, f"{cat}.{n}", cat, desc, schema), fn) for n, cat, desc, schema, fn in specs]

    def fs_list_dir(self, args: dict[str, Any]) -> dict[str, Any]:
        target = self._safe_path(args.get("path", "."))
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {args.get('path', '.')}")
        if target.is_file():
            rel = target.relative_to(self.root_dir).as_posix()
            return {"path": rel, "entries": [{"path": rel, "type": "file", "size": target.stat().st_size}], "truncated": False}
        pattern, limit = str(args.get("glob") or "*"), max(1, min(500, int(args.get("limit", 50))))
        entries, truncated = [], False
        for p in sorted(target.rglob(pattern) if bool(args.get("recursive", False)) else target.glob(pattern), key=lambda x: x.as_posix()):
            if any(part in self._SKIP_DIRS for part in p.relative_to(self.root_dir).parts):
                continue
            if len(entries) >= limit:
                truncated = True
                break
            entries.append({"path": p.relative_to(self.root_dir).as_posix(), "type": "dir" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0})
        return {"path": target.relative_to(self.root_dir).as_posix() or ".", "entries": entries, "count": len(entries), "truncated": truncated}

    def fs_read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        if not (rel_arg := args.get("path")):
            raise ValueError("Missing required argument 'path'")
        target = self._safe_path(str(rel_arg))
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_arg}")
        start = max(1, int(args.get("start_line", 1)))
        end = min(start + 399, max(start, int(args.get("end_line", start + 119))))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start - 1 : end]
        return {"path": target.relative_to(self.root_dir).as_posix(), "start_line": start, "end_line": min(len(lines), start + len(sliced) - 1) if sliced else start - 1, "total_lines": len(lines), "content": "\n".join(f"{start + i}: {ln}" for i, ln in enumerate(sliced))}

    def fs_search_text(self, args: dict[str, Any]) -> dict[str, Any]:
        if not (pattern := str(args.get("pattern") or "")):
            raise ValueError("Missing required argument 'pattern'")
        base, max_hits = self._safe_path(args.get("path", ".")), max(1, min(200, int(args.get("max_hits", 30))))
        rx = re.compile(pattern if bool(args.get("regex", False)) else re.escape(pattern))
        files = [base] if base.is_file() else sorted(base.rglob(str(args.get("glob") or "*")), key=lambda x: x.as_posix())
        hits, truncated = [], False
        for fp in files:
            if not fp.is_file() or fp.suffix.lower() in self._SKIP_EXTS or any(p in self._SKIP_DIRS for p in fp.relative_to(self.root_dir).parts):
                continue
            with suppress(Exception):
                if fp.stat().st_size > 2 * 1024 * 1024:
                    continue
                with fp.open("r", encoding="utf-8", errors="replace") as f:
                    for idx, line in enumerate(f, 1):
                        if rx.search(line):
                            hits.append({"path": fp.relative_to(self.root_dir).as_posix(), "line": idx, "text": line.rstrip("\r\n")[:240]})
                            if len(hits) >= max_hits:
                                truncated = True
                                break
            if truncated:
                break
        return {"pattern": pattern, "hits": hits, "count": len(hits), "truncated": truncated}

    def _load_notes(self) -> dict[str, Any]:
        if self._notes_path.exists():
            with suppress(Exception):
                if isinstance(data := json.loads(self._notes_path.read_text(encoding="utf-8")), dict):
                    return data
        return {}

    def _save_notes(self, data: dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._notes_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._notes_path)

    def notes_get(self, args: dict[str, Any]) -> dict[str, Any]:
        with self._notes_lock:
            data = self._load_notes()
        if (key := args.get("key")) is None:
            return {"keys": sorted(data.keys()), "count": len(data)}
        k = str(key)
        return {"key": k, "found": k in data, "value": data.get(k)}

    def notes_set(self, args: dict[str, Any]) -> dict[str, Any]:
        if not (key := args.get("key")):
            raise ValueError("Missing required argument 'key'")
        k, val = str(key), args.get("value")
        with self._notes_lock:
            data = self._load_notes()
            if val is None:
                existed = k in data
                data.pop(k, None)
                self._save_notes(data)
                return {"key": k, "deleted": existed}
            data[k] = val
            self._save_notes(data)
            return {"key": k, "saved": True}

    def sys_time_now(self, args: dict[str, Any]) -> dict[str, Any]:
        now = datetime.datetime.now().astimezone()
        return {"iso": now.isoformat(timespec="seconds"), "date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M:%S"), "weekday": now.strftime("%A"), "tz": now.tzname() or "local"}

    def fs_read_outline(self, args: dict[str, Any]) -> dict[str, Any]:
        return read_outline(self._safe_path(args.get("path", "")))

    def web_search(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.web_engine.web_search(str(args.get("query") or ""), mode=str(args.get("mode") or "hedged"), max_results=int(args.get("max_results") or 6))

    def web_fetch(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.web_engine.web_fetch(str(args.get("url") or ""), bypass_cache=bool(args.get("bypass_cache", False)))

    def web_read(self, args: dict[str, Any]) -> dict[str, Any]:
        secs = args.get("sections")
        return self.web_engine.web_read(str(args.get("url") or ""), content_id=args.get("content_id"), sections=[int(x) for x in secs] if isinstance(secs, list) else None, max_chars=int(args.get("max_chars") or 8000))

    def math_eval_expr(self, args: dict[str, Any]) -> dict[str, Any]:
        if not (expr := str(args.get("expr") or "")).strip():
            raise ValueError("Missing required argument 'expr'")
        return {"expr": expr, "value": _eval_math_ast(expr)}


class McpHub:
    """Progressive Disclosure registry unifying Built-in and Stdio MCP tools."""

    def __init__(self, root_dir: Path | str, data_dir: Path | str, config_path: Path | str | None = None) -> None:
        self.root_dir, self.data_dir = Path(root_dir).resolve(), Path(data_dir).resolve()
        self.config_path = Path(config_path).resolve() if config_path else (self.data_dir / "mcp_servers.json")
        self.tools: dict[str, McpTool] = {}
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._clients: dict[str, McpStdioClient] = {}
        self.server_errors: dict[str, str] = {}
        self.builtin = BuiltinProvider(self.root_dir, self.data_dir)
        for tool, handler in self.builtin.tool_defs():
            self._register(tool, handler)
        self._load_config()

    def _register(self, tool: McpTool, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.tools[tool.full_name], self._handlers[tool.full_name] = tool, handler

    def _load_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.server_errors["_config"] = str(exc)
            return
        for name, spec in (cfg.get("servers") if isinstance(cfg, dict) and isinstance(cfg.get("servers"), dict) else {}).items():
            if not isinstance(spec, dict) or not spec.get("enabled", True) or not isinstance(cmd := spec.get("command"), list) or not cmd:
                continue
            try:
                self.register_stdio_server(
                    name=str(name), command=[str(c) for c in cmd], category=str(spec.get("category") or name),
                    env=spec.get("env") if isinstance(spec.get("env"), dict) else None,
                    cwd=str(spec["cwd"]) if spec.get("cwd") else None, timeout_sec=float(spec.get("timeout_sec", 15.0)),
                )
            except Exception as exc:
                self.server_errors[str(name)] = str(exc)

    def register_stdio_server(
        self, name: str, command: list[str], category: str = "mcp",
        env: dict[str, str] | None = None, cwd: str | None = None, timeout_sec: float = 15.0,
    ) -> list[McpTool]:
        if name in self._clients:
            self._clients[name].close()
        client = McpStdioClient(name=name, command=command, env=env, cwd=cwd, timeout_sec=timeout_sec)
        try:
            client.initialize()
            raw_tools = client.list_tools()
        except Exception:
            client.close()
            raise
        self._clients[name] = client
        added: list[McpTool] = []
        for raw in raw_tools:
            if not (t_name := str(raw.get("name") or "").strip()):
                continue
            full_name = t_name if t_name.startswith(f"{name}.") else f"{name}.{t_name}"
            desc = str(raw.get("description") or "").strip()
            schema = raw.get("inputSchema") if isinstance(raw.get("inputSchema"), dict) else _obj_schema({})
            tool = McpTool(name, t_name, full_name, category, desc.splitlines()[0][:140] if desc else f"MCP tool from {name}", schema)
            self._register(tool, lambda args, _c=client, _tn=t_name: self._invoke_stdio(_c, _tn, args))
            added.append(tool)
        return added

    @staticmethod
    def _invoke_stdio(client: McpStdioClient, tool_name: str, arguments: dict[str, Any]) -> Any:
        res = client.call_tool(tool_name, arguments)
        if res.get("isError"):
            texts = [str(c.get("text", "")) for c in (res.get("content") or []) if isinstance(c, dict)]
            raise RuntimeError(" ".join(texts).strip() or "MCP tool returned isError=true")
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        if isinstance(content := res.get("content"), list):
            texts = [str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text"]
            if len(texts) == 1:
                if (txt := texts[0].strip()).startswith(("{", "[")):
                    with suppress(json.JSONDecodeError):
                        return json.loads(txt)
                return texts[0]
            if texts:
                return "\n".join(texts)
        return res

    def categories(self) -> list[str]:
        return list(dict.fromkeys(t.category for t in self.tools.values()))

    def attach_memory(self, memory_kg: Any, session_store: Any) -> None:
        """Register progressive memory pointer-disclosure tools under category 'memory'."""
        if memory_kg is not None:
            self._register(
                McpTool("builtin", "search_kg", "memory.search_kg", "memory", "Search temporal knowledge graph via Personalized PageRank & episodic pointers.", _obj_schema({"query": {"type": "string"}, "top_k": {"type": "integer", "default": 6, "minimum": 1, "maximum": 20}}, ["query"])),
                lambda args: memory_kg.query_ppr(str(args.get("query") or ""), int(args.get("top_k", 6))),
            )
        if session_store is not None:
            self._register(
                McpTool("builtin", "read_turn", "memory.read_turn", "memory", "Fetch exact verbatim user/assistant messages for a session turn pointer.", _obj_schema({"session_id": {"type": "string"}, "turn_id": {"type": "integer", "minimum": 1}}, ["session_id", "turn_id"])),
                lambda args: session_store.get_turn(str(args.get("session_id") or ""), int(args.get("turn_id", 0))) or {"found": False, "session_id": str(args.get("session_id") or ""), "turn_id": int(args.get("turn_id", 0))},
            )

    def catalog_summary(self, categories: list[str] | None = None) -> str:
        cat_filter = {c.strip() for c in categories if c and c.strip()} if categories else None
        grouped: dict[str, list[McpTool]] = {}
        for t in self.tools.values():
            if cat_filter is None or t.category in cat_filter:
                grouped.setdefault(t.category, []).append(t)
        return "\n".join(ln for cat, items in grouped.items() for ln in [f"[{cat}]", *(f"  - {t.full_name}: {t.summary}" for t in items)])

    def _resolve_tool(self, query: str) -> McpTool | None:
        if query in self.tools:
            return self.tools[query]
        matches = [t for t in self.tools.values() if t.name == query]
        return matches[0] if len(matches) == 1 else None

    def describe_tools(self, names: list[str]) -> dict[str, Any]:
        described, seen, missing = [], set(), []
        for q in names:
            if not (qs := str(q).strip()):
                continue
            if qs == "*" or qs.endswith(":*"):
                cat = qs[:-2] if qs.endswith(":*") else None
                matched = [t for t in self.tools.values() if cat is None or t.category == cat]
                if not matched:
                    missing.append(qs)
                for t in matched:
                    if t.full_name not in seen:
                        seen.add(t.full_name)
                        described.append(t.describe_dict())
            elif (t := self._resolve_tool(qs)) is None:
                missing.append(qs)
            elif t.full_name not in seen:
                seen.add(t.full_name)
                described.append(t.describe_dict())
        return {"tools": described, "missing": missing}

    def estimate_tokens_saved(self) -> dict[str, Any]:
        c_chars = len(self.catalog_summary())
        f_chars = len(json.dumps([{"name": t.full_name, "description": t.summary, "inputSchema": t.input_schema} for t in self.tools.values()], ensure_ascii=False))
        saved = max(0, f_chars - c_chars)
        return {"tool_count": len(self.tools), "compact_chars": c_chars, "full_schema_chars": f_chars, "saved_chars": saved, "tokens_saved": saved // 4, "reduction_pct": round(100.0 * saved / max(1, f_chars), 1)}

    def call_tool(self, full_name: str, arguments: dict[str, Any] | None = None, max_chars: int = 16000) -> dict[str, Any]:
        if (tool := self._resolve_tool(str(full_name).strip())) is None:
            return {"ok": False, "tool": str(full_name), "error": f"Unknown tool: {full_name}"}
        try:
            raw_res = self._handlers[tool.full_name](arguments if isinstance(arguments, dict) else {})
            serialized = json.dumps(raw_res, ensure_ascii=False, default=str)
            truncated = len(serialized) > max_chars
            result: Any = (raw_res[:max_chars] + "\n...[truncated]" if isinstance(raw_res, str) else serialized[:max_chars] + "...[truncated]") if truncated else raw_res
            return {"ok": True, "tool": tool.full_name, "result": result, "truncated": truncated}
        except Exception as exc:
            return {"ok": False, "tool": tool.full_name, "error": str(exc)}

    def close(self) -> None:
        for client in list(self._clients.values()):
            client.close()
        self._clients.clear()
        with suppress(Exception):
            self.builtin.web_engine.close()
