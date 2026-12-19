# -*- coding: utf-8 -*-
"""AMATERASU PTC (Programmatic Tool Calling): Ultra-fast in-process AST-sandboxed Python batch tool runner."""
from __future__ import annotations

import collections
import datetime
import decimal
import fractions
import functools
import io
import itertools
import json
import math
import operator
import re
import statistics
import string
import textwrap
import time
from typing import Any, Callable

from .code_sandbox import validate_code

_SAFE_MODULES: dict[str, Any] = {
    "math": math,
    "json": json,
    "re": re,
    "statistics": statistics,
    "collections": collections,
    "itertools": itertools,
    "datetime": datetime,
    "fractions": fractions,
    "decimal": decimal,
    "functools": functools,
    "operator": operator,
    "string": string,
    "textwrap": textwrap,
}

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "filter": filter, "float": float, "frozenset": frozenset, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max, "min": min, "pow": pow, "range": range,
    "repr": repr, "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError,
}


def run_ptc_script(
    code: str,
    invoke_tool: Callable[[str, dict[str, Any]], dict[str, Any]],
    max_calls: int = 12,
    max_stdout: int = 12000,
) -> dict[str, Any]:
    """Execute a short AST-validated Python script that orchestrates harness tools in 1 LLM turn."""
    err = validate_code(code)
    if err is not None:
        return {"ok": False, "error": f"PTC validation failed: {err}", "tool_calls": 0}

    t0 = time.perf_counter()
    stdout_buf = io.StringIO()
    call_log: list[dict[str, Any]] = []

    def _safe_print(*args: Any, sep: str = " ", end: str = "\n") -> None:
        if stdout_buf.tell() < max_stdout * 2:
            stdout_buf.write(sep.join(str(a) for a in args) + end)

    def _safe_import(name: str, _g: Any = None, _l: Any = None, _f: Any = (), _lvl: int = 0) -> Any:
        root = str(name).split(".", 1)[0]
        if root not in _SAFE_MODULES:
            raise ImportError(f"Disallowed import in PTC: {name}")
        return _SAFE_MODULES[root]

    def call_tool(name: str, **kwargs: Any) -> dict[str, Any]:
        if len(call_log) >= max_calls:
            raise RuntimeError(f"PTC max tool call limit ({max_calls}) exceeded")
        tn = str(name or "").strip()
        if tn == "run_ptc":
            raise RuntimeError("Recursive run_ptc is disallowed")
        res = invoke_tool(tn, dict(kwargs))
        call_log.append({"tool": tn, "ok": bool(isinstance(res, dict) and res.get("ok"))})
        return res

    env_builtins = dict(_SAFE_BUILTINS)
    env_builtins["print"] = _safe_print
    env_builtins["__import__"] = _safe_import
    ns: dict[str, Any] = {
        "__builtins__": env_builtins,
        "call_tool": call_tool,
        "tool": call_tool,
        "json": json,
        "re": re,
        "math": math,
    }
    try:
        exec(compile(code, "<amaterasu_ptc>", "exec"), ns, ns)
        out = stdout_buf.getvalue()[:max_stdout]
        return {
            "ok": True,
            "stdout": out,
            "tool_calls": len(call_log),
            "calls": call_log,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "stdout": stdout_buf.getvalue()[:max_stdout],
            "tool_calls": len(call_log),
            "calls": call_log,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
