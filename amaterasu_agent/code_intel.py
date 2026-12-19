# -*- coding: utf-8 -*-
"""AMATERASU Code Intelligence & Telemetry: Outline-First code reader, Post-Edit Auto-Diagnostics, and Flight Recorder."""
from __future__ import annotations

import ast, json, re, time
from pathlib import Path
from typing import Any

_CUDA_CPP_RX = re.compile(
    r"^\s*(?:(?:__global__|__device__|__host__|static|inline|extern|virtual|constexpr|template\s*<[^>]*>)\s+)*"
    r"(?:(class|struct|namespace|enum)\s+([A-Za-z_][A-Za-z0-9_]*)|"
    r"([A-Za-z_][A-Za-z0-9_:*&<>,\s]{1,60}?)\s+([A-Za-z_~][A-Za-z0-9_:]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:\{|$))"
)
_JS_TS_RX = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:(class|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)|function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(|(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?\()"
)

def read_outline(fp: Path, max_items: int = 200) -> dict[str, Any]:
    if not fp.exists() or not fp.is_file():
        return {"ok": False, "error": f"File not found: {fp}"}
    text = fp.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    ext = fp.suffix.lower()
    items: list[dict[str, Any]] = []

    if ext == ".py":
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = "class" if isinstance(node, ast.ClassDef) else "def"
                    sig = lines[node.lineno - 1].strip()[:120]
                    items.append({"kind": kind, "name": node.name, "start": node.lineno, "end": int(node.end_lineno or node.lineno), "sig": sig})
            items.sort(key=lambda x: x["start"])
        except SyntaxError as e:
            return {"ok": False, "total_lines": len(lines), "error": f"SyntaxError line {e.lineno}: {e.msg}"}
    elif ext in (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh"):
        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if not s or s.startswith(("//", "/*", "*", "#", "if ", "for ", "while ", "switch ", "return ")):
                continue
            m = _CUDA_CPP_RX.match(line)
            if m:
                kind = m.group(1) or "func"
                name = m.group(2) or m.group(4) or ""
                if name and name not in ("if", "for", "while", "switch", "catch"):
                    items.append({"kind": kind, "name": name, "start": idx, "sig": s[:120]})
    elif ext in (".js", ".jsx", ".ts", ".tsx", ".mjs"):
        for idx, line in enumerate(lines, 1):
            m = _JS_TS_RX.match(line)
            if m:
                name = m.group(2) or m.group(3) or m.group(4) or ""
                items.append({"kind": m.group(1) or "func", "name": name, "start": idx, "sig": line.strip()[:120]})
    elif ext in (".md", ".markdown"):
        for idx, line in enumerate(lines, 1):
            m = re.match(r"^(#{1,4})\s+(.+)$", line)
            if m:
                items.append({"kind": f"h{len(m.group(1))}", "name": m.group(2).strip()[:100], "start": idx})
    elif ext == ".json":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                items = [{"kind": "key", "name": str(k), "type": type(v).__name__} for k, v in list(obj.items())[:max_items]]
        except Exception as e:
            return {"ok": False, "total_lines": len(lines), "error": f"JSON error: {e}"}

    return {"ok": True, "path": fp.name, "total_lines": len(lines), "count": len(items), "outline": items[:max_items], "truncated": len(items) > max_items}

def post_edit_diagnostics(fp: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    ext = fp.suffix.lower()
    if not fp.exists() or not fp.is_file():
        return {"ok": True, "checked": False}
    text = fp.read_text(encoding="utf-8", errors="replace")
    if ext == ".py":
        try:
            ast.parse(text, filename=str(fp))
            return {"ok": True, "checked": True, "checker": "ast.parse", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except SyntaxError as e:
            return {"ok": False, "checked": True, "checker": "ast.parse", "error": f"Line {e.lineno}:{e.offset}: {e.msg}", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    if ext == ".json":
        try:
            json.loads(text)
            return {"ok": True, "checked": True, "checker": "json.loads", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as e:
            return {"ok": False, "checked": True, "checker": "json.loads", "error": str(e), "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    if ext in (".c", ".cpp", ".cu", ".cuh", ".h", ".hpp"):
        cleaned = re.sub(r"//.*?$|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", "", text, flags=re.M | re.S)
        diff = cleaned.count("{") - cleaned.count("}")
        if diff != 0:
            return {"ok": False, "checked": True, "checker": "brace_balance", "error": f"Unbalanced braces: '{{' - '}}' = {diff}", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return {"ok": True, "checked": True, "checker": "brace_balance", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}
    return {"ok": True, "checked": False}

class FlightRecorder:
    """Append-only JSONL trace logger for harness turn & tool latency/telemetry."""

    def __init__(self, traces_dir: Path, task_id: str) -> None:
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.traces_dir / f"{task_id}.jsonl"
        self.task_id = task_id

    def log(self, event: str, **fields: Any) -> None:
        rec = {"ts": round(time.time(), 3), "task_id": self.task_id, "event": event, **fields}
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass
