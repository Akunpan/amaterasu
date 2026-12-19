"""Isolated Python code execution sandbox with local loopback MCP RPC bridge."""

from __future__ import annotations

import ast
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .mcp_hub import McpHub

ALLOWED_IMPORTS: frozenset[str] = frozenset({
    "math",
    "json",
    "re",
    "statistics",
    "collections",
    "itertools",
    "datetime",
    "fractions",
    "decimal",
    "functools",
    "operator",
    "string",
    "textwrap",
})

BLOCKED_CALLS: frozenset[str] = frozenset({
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "memoryview",
})

def validate_code(code: str) -> str | None:
    """Validate Python source via AST before spawning a sandbox process."""
    if not isinstance(code, str) or not code.strip():
        return "Empty Python code"
    if len(code) > 32768:
        return "Code exceeds 32 KB limit"
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"SyntaxError at line {exc.lineno}: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    return f"Disallowed import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                return "Relative imports are disallowed in sandbox"
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                return f"Disallowed import: '{node.module}'"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"Disallowed dunder attribute: '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_CALLS or node.id.startswith("__"):
                return f"Disallowed symbol: '{node.id}'"
    return None

_SANDBOX_RUNNER = r"""
import collections, datetime, decimal, fractions, functools, itertools, json, math, operator, re, statistics, string, sys, textwrap, urllib.error, urllib.request
from decimal import Decimal
from fractions import Fraction

for _s in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_ALLOWED = frozenset(json.loads(sys.argv[1]))
_payload = json.loads(sys.stdin.read())
_URL = _payload["url"]
_TOKEN = _payload["token"]
_CODE = _payload["code"]

def _rpc(path, body):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        _URL + path,
        data=data,
        headers={"Content-Type": "application/json", "X-Sandbox-Token": _TOKEN},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            err_obj = json.loads(raw)
            raise RuntimeError(err_obj.get("error") or raw)
        except json.JSONDecodeError:
            raise RuntimeError(f"MCP HTTP {e.code}: {raw}")

class McpBridge:
    def list_tools(self, categories=None):
        if isinstance(categories, str):
            cats = [categories]
        elif categories is None:
            cats = None
        else:
            cats = list(categories)
        res = _rpc("/list", {"categories": cats})
        return res.get("catalog", "")

    def describe(self, *names):
        flat = []
        for n in names:
            if isinstance(n, (list, tuple, set)):
                flat.extend(str(x) for x in n)
            else:
                flat.append(str(n))
        return _rpc("/describe", {"names": flat})

    def call_raw(self, name, args=None, **kwargs):
        merged = dict(args) if isinstance(args, dict) else {}
        merged.update(kwargs)
        return _rpc("/call", {"name": str(name), "arguments": merged})

    def call(self, name, args=None, **kwargs):
        res = self.call_raw(name, args=args, **kwargs)
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or f"Tool '{name}' failed")
        return res.get("result")

_orig_import = __import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if level != 0 or root not in _ALLOWED:
        raise ImportError(f"Import '{name}' is not allowed in sandbox")
    return _orig_import(name, globals, locals, fromlist, 0)

_safe_builtins = {
    "__build_class__": __build_class__,
    "__import__": _safe_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "callable": callable,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "object": object,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "AssertionError": AssertionError,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "ZeroDivisionError": ZeroDivisionError,
}

_env = {
    "__builtins__": _safe_builtins,
    "mcp": McpBridge(),
    "math": math,
    "json": json,
    "re": re,
    "statistics": statistics,
    "collections": collections,
    "itertools": itertools,
    "datetime": datetime,
    "decimal": decimal,
    "fractions": fractions,
    "functools": functools,
    "operator": operator,
    "string": string,
    "textwrap": textwrap,
    "Fraction": Fraction,
    "Decimal": Decimal,
}

exec(compile(_CODE, "<mcp_sandbox>", "exec"), _env, _env)
"""

def _truncate(s: str, limit: int) -> tuple[str, bool]:
    if len(s) <= limit:
        return s, False
    return s[:limit] + f"\n...[truncated {len(s) - limit} chars]", True

class CodeSandbox:
    """Executes restricted Python in an isolated -I subprocess bridged to McpHub."""

    def __init__(
        self,
        hub: McpHub,
        timeout_sec: float = 10.0,
        max_calls: int = 16,
        max_output_chars: int = 4000,
    ) -> None:
        self.hub = hub
        self.timeout_sec = float(timeout_sec)
        self.max_calls = int(max_calls)
        self.max_output_chars = int(max_output_chars)

    def execute(self, code: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        ast_err = validate_code(code)
        if ast_err is not None:
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "error": f"Security validation failed: {ast_err}",
                "mcp_calls": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        token = secrets.token_hex(16)
        call_lock = threading.Lock()
        state = {"mcp_calls": 0}
        hub = self.hub
        max_calls = self.max_calls

        class RpcHandler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, code_status: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code_status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                if self.headers.get("X-Sandbox-Token", "") != token:
                    return self._send(403, {"ok": False, "error": "Invalid sandbox token"})
                cl = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8", errors="replace"))
                    if not isinstance(req, dict):
                        req = {}
                except Exception:
                    return self._send(400, {"ok": False, "error": "Invalid JSON body"})

                if self.path == "/list":
                    cats = req.get("categories")
                    return self._send(200, {"catalog": hub.catalog_summary(cats)})
                if self.path == "/describe":
                    names = req.get("names") or []
                    return self._send(200, hub.describe_tools(list(names)))
                if self.path == "/call":
                    with call_lock:
                        if state["mcp_calls"] >= max_calls:
                            return self._send(
                                429,
                                {
                                    "ok": False,
                                    "error": f"Max MCP call limit ({max_calls}) exceeded",
                                },
                            )
                        state["mcp_calls"] += 1
                    name = str(req.get("name") or "")
                    arguments = req.get("arguments")
                    if not isinstance(arguments, dict):
                        arguments = {}
                    res = hub.call_tool(name, arguments)
                    return self._send(200, res)
                return self._send(404, {"ok": False, "error": f"Unknown RPC path: {self.path}"})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), RpcHandler)
        port = srv.server_address[1]
        srv_thread = threading.Thread(
            target=lambda: srv.serve_forever(poll_interval=0.05),
            name="mcp-sandbox-rpc",
            daemon=True,
        )
        srv_thread.start()

        env: dict[str, str] = {
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        for k in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "TEMP", "TMP"):
            v = os.environ.get(k)
            if v:
                env[k] = v

        payload = json.dumps(
            {
                "url": f"http://127.0.0.1:{port}",
                "token": token,
                "code": code,
            },
            ensure_ascii=False,
        )

        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "-c",
                    _SANDBOX_RUNNER,
                    json.dumps(sorted(ALLOWED_IMPORTS)),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            out, err = proc.communicate(input=payload, timeout=self.timeout_sec)
            out_t, _ = _truncate(out or "", self.max_output_chars)
            err_t, _ = _truncate(err or "", self.max_output_chars)
            ok = proc.returncode == 0
            err_msg = None
            if not ok:
                lines = [ln for ln in err_t.strip().splitlines() if ln.strip()]
                err_msg = lines[-1] if lines else f"Sandbox exited with code {proc.returncode}"
            return {
                "ok": ok,
                "stdout": out_t,
                "stderr": err_t,
                "error": err_msg,
                "mcp_calls": state["mcp_calls"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    proc.kill()
                    proc.communicate(timeout=2.0)
                except Exception:
                    pass
            return {
                "ok": False,
                "stdout": "",
                "stderr": "",
                "error": f"Timeout exceeded ({self.timeout_sec}s)",
                "mcp_calls": state["mcp_calls"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
            srv_thread.join(timeout=1.0)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced ```python code blocks (or raw snippet) from model output."""
    if not isinstance(text, str) or not text.strip():
        return []
    blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return [cleaned] if cleaned else []

def select_best_of_k(
    candidates: list[str],
    sandbox: CodeSandbox,
    test_suffix: str = "",
) -> dict[str, Any]:
    """Verify K parallel worldline code candidates in CodeSandbox and pick the first passing branch."""
    results: list[dict[str, Any]] = []
    best_index = -1
    best_code = ""
    best_stdout = ""
    suffix = ("\n\n" + test_suffix.strip() + "\n") if test_suffix and test_suffix.strip() else ""

    for idx, raw_text in enumerate(candidates):
        blocks = extract_python_blocks(raw_text)
        code = blocks[-1] if blocks else ""
        if not code:
            results.append({
                "index": idx,
                "ok": False,
                "error": "No Python code block extracted",
                "stdout": "",
                "elapsed_ms": 0.0,
            })
            continue
        run_src = f"{code}{suffix}"
        res = sandbox.execute(run_src)
        entry = {
            "index": idx,
            "ok": bool(res.get("ok")),
            "error": res.get("error"),
            "stdout": res.get("stdout", ""),
            "elapsed_ms": res.get("elapsed_ms", 0.0),
            "code": code,
        }
        results.append(entry)
        if entry["ok"] and best_index < 0:
            best_index = idx
            best_code = code
            best_stdout = entry["stdout"]

    return {
        "ok": best_index >= 0,
        "best_index": best_index,
        "code": best_code,
        "stdout": best_stdout,
        "passed_count": sum(1 for r in results if r["ok"]),
        "total_branches": len(candidates),
        "results": results,
    }
