import argparse
import base64
import concurrent.futures
import copy
import html
import json
import pickle
import re
import statistics
import subprocess
import sys
import tempfile
try:
    from amaterasu_bench.diff_fuzzer import find_counterexample_with_llm
except Exception:
    try:
        from diff_fuzzer import find_counterexample_with_llm
    except Exception:
        find_counterexample_with_llm = None
import time
import urllib.parse
import urllib.request
import zlib
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CACHE_DIR = BASE_DIR / "datasets" / "aa_hard_cache"
USERDATA_DIR = PROJECT_ROOT / "workspace" / "userdata" / "bench_reports"
OUT_DIR = USERDATA_DIR if USERDATA_DIR.exists() else (BASE_DIR / "reports")
RES_DIR = OUT_DIR / "aa_hard"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UA = {"User-Agent": "amaterasu-bench/1.0"}

def _urlopen(req: urllib.request.Request, timeout: int):
    host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)

def _download_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            wait = 2 * attempt
            print(f"  [retry {attempt}/{retries}] {e} -> {wait}s wait...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Download failed: {url} ({last_err})")

def _http_get_json(url: str, timeout: int = 45) -> dict:
    return json.loads(_download_bytes(url, timeout=timeout, retries=3).decode("utf-8"))

def _hf_fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> List[dict]:
    q = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    data = _http_get_json(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60)
    return [x["row"] for x in data.get("rows", [])]

def _split_think(content: str, enable_thinking: bool = False) -> Tuple[str, str]:
    if "</think>" in content:
        head, tail = content.split("</think>", 1)
        rp = head.split("<think>", 1)[1] if "<think>" in head else head
        return tail, rp
    if "<think>" in content:
        ap, rp = content.split("<think>", 1)
        return ap, rp
    if enable_thinking:
        return "", content
    return content, ""

def stream_chat(
    base_url: str,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int,
    api_key: str,
    timeout_s: int = 900,
    reasoning_effort: str = "",
    enable_thinking: bool = False,
    rp: float = -1.0,
    post_think_temp: float = -1.0,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    eff_rp = rp if rp >= 0.0 else (1.0 if enable_thinking else 1.05)
    payload = {
        "model": model,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": eff_rp,
        "enable_thinking": bool(enable_thinking),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if post_think_temp >= 0.0:
        payload["post_think_temp"] = float(post_think_temp)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=({"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"} if (api_key and api_key != "EMPTY") else {"Content-Type": "application/json"}),
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok = None
    r_parts: List[str] = []
    a_parts: List[str] = []
    usage: dict = {}
    finish_reason = "unknown"
    in_think = False
    chunks = 0

    with _urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            try:
                obj = json.loads(ds)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if not ch:
                continue
            if ch[0].get("finish_reason"):
                finish_reason = ch[0]["finish_reason"]
            d = ch[0].get("delta") or {}
            rc = d.get("reasoning_content") or d.get("reasoning") or ""
            ct = d.get("content") or ""
            now = time.perf_counter()
            if rc:
                chunks += 1
                if first_tok is None:
                    first_tok = now
                r_parts.append(rc)
            if ct:
                chunks += 1
                if first_tok is None:
                    first_tok = now
                seg = ct
                if "<think>" in seg:
                    in_think = True
                    seg = seg.split("<think>", 1)[1]
                if in_think:
                    if "</think>" in seg:
                        rp_seg, ap_seg = seg.split("</think>", 1)
                        r_parts.append(rp_seg)
                        in_think = False
                        if ap_seg:
                            a_parts.append(ap_seg)
                    else:
                        r_parts.append(seg)
                else:
                    a_parts.append(seg)

    t1 = time.perf_counter()
    ttft = (first_tok - t0) if first_tok is not None else (t1 - t0)
    e2e = max(1e-6, t1 - t0)
    gen = max(1e-6, e2e - ttft)
    out_tok = int(usage.get("completion_tokens") or max(1, chunks))
    return {
        "answer": "".join(a_parts),
        "reasoning": "".join(r_parts),
        "finish_reason": finish_reason,
        "out_tokens": out_tok,
        "e2e_s": e2e,
        "tok_s": out_tok / gen,
    }

def fork_chat(
    base_url: str,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int,
    fork_k: int,
    temps: List[float],
    api_key: str,
    timeout_s: int = 900,
    enable_thinking: bool = False,
    reasoning_effort: str = "",
    rp: float = -1.0,
    stop_mode: int = 0,
    post_think_temp: float = -1.0,
) -> dict:
    url = base_url.rstrip("/") + "/chat/fork"
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    br_temps = [temps[i] if i < len(temps) else temps[-1] for i in range(fork_k)]
    eff_rp = rp if rp > 0 else (1.0 if (enable_thinking or reasoning_effort in ("low", "medium", "high", "xhigh")) else 1.05)
    payload = {
        "model": model,
        "messages": msgs,
        "max_tokens": min(32768, max(1, int(max_tokens))),
        "branches": fork_k,
        "temperatures": br_temps,
        "top_p": 0.95,
        "repetition_penalty": eff_rp,
        "enable_thinking": bool(enable_thinking),
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if stop_mode > 0:
        payload["stop_mode"] = int(stop_mode)
    if post_think_temp >= 0.0:
        payload["post_think_temp"] = float(post_think_temp)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=({"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"} if (api_key and api_key != "EMPTY") else {"Content-Type": "application/json"}),
        method="POST",
    )
    t0 = time.perf_counter()
    with _urlopen(req, timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    e2e = max(1e-6, time.perf_counter() - t0)
    if obj.get("error"):
        raise RuntimeError(f"fork endpoint error: {obj.get('error')}")
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError("fork endpoint returned empty choices")
    stats = obj.get("amaterasu_stats") or {}
    branches = []
    tot_tok = 0
    for ch in choices:
        txt = (ch.get("message") or {}).get("content") or ""
        ans, reas = _split_think(txt, enable_thinking)
        tk = int(ch.get("tokens") or 0)
        tot_tok += tk
        branches.append({
            "index": int(ch.get("index", len(branches))),
            "answer": ans,
            "reasoning": reas,
            "finish_reason": ch.get("finish_reason") or "unknown",
            "out_tokens": tk,
        })
    eff_tps = float(stats.get("eff_tok_s") or (tot_tok / e2e))
    fork_ms = float(stats.get("fork_ms") or 0.0)
    b0 = branches[0]
    return {
        "branches": branches,
        "answer": b0["answer"],
        "reasoning": b0["reasoning"],
        "finish_reason": b0["finish_reason"],
        "out_tokens": b0["out_tokens"],
        "total_tokens": int(stats.get("total_tokens") or tot_tok),
        "e2e_s": e2e,
        "tok_s": eff_tps,
        "fork_ms": fork_ms,
    }

def _majority_vote(items: List[Tuple[bool, str, bool, str]]) -> Tuple[bool, str]:
    counts: Dict[str, int] = {}
    first_meta: Dict[str, Tuple[bool, str]] = {}
    for is_valid, key, ok, disp in items:
        if not is_valid:
            continue
        counts[key] = counts.get(key, 0) + 1
        if key not in first_meta:
            first_meta[key] = (ok, disp)
    if not counts:
        return items[0][2], items[0][3]
    best_key = max(counts.keys(), key=lambda k: counts[k])
    return first_meta[best_key]

def batch_chat(
    base_url: str,
    model: str,
    items: List[Tuple[str, str]],
    max_tokens: int,
    api_key: str,
    timeout_s: int = 900,
    enable_thinking: bool = False,
    max_parallel: int = 4,
    rp: float = -1.0,
    reasoning_effort: str = "",
) -> dict:
    url = base_url.rstrip("/") + "/chat/batch"
    req_items = []
    prompts_chatml = []
    for sys_msg, prompt in items:
        msgs = []
        s = ""
        if sys_msg:
            msgs.append({"role": "system", "content": sys_msg})
            s += f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        msgs.append({"role": "user", "content": prompt})
        s += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        s += "<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        it_obj = {"messages": msgs, "enable_thinking": bool(enable_thinking)}
        if reasoning_effort:
            it_obj["reasoning_effort"] = reasoning_effort
        req_items.append(it_obj)
        prompts_chatml.append(s)
    eff_rp = rp if rp >= 0.0 else (1.0 if enable_thinking else 1.05)
    payload = {
        "model": model,
        "items": req_items,
        "messages_list": [it["messages"] for it in req_items],
        "prompts": prompts_chatml,
        "max_tokens": min(8192, max(1, int(max_tokens))),
        "repetition_penalty": eff_rp,
        "enable_thinking": bool(enable_thinking),
        "max_parallel": max(1, min(8, int(max_parallel))),
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=({"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"} if (api_key and api_key != "EMPTY") else {"Content-Type": "application/json"}),
        method="POST",
    )
    t0 = time.perf_counter()
    with _urlopen(req, timeout=max(int(timeout_s), 2400)) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    e2e = max(1e-6, time.perf_counter() - t0)
    if obj.get("error"):
        raise RuntimeError(f"batch endpoint error: {obj.get('error')}")
    choices = obj.get("choices") or []
    if len(choices) != len(items):
        raise RuntimeError(f"batch endpoint returned {len(choices)} choices for {len(items)} items")
    stats = obj.get("amaterasu_stats") or {}
    results = []
    tot_tok = 0
    for ch in choices:
        txt = (ch.get("message") or {}).get("content") or ""
        ans, reas = _split_think(txt, enable_thinking)
        tk = int(ch.get("tokens") or 0)
        tot_tok += tk
        results.append({
            "answer": ans,
            "reasoning": reas,
            "finish_reason": ch.get("finish_reason") or "unknown",
            "out_tokens": tk,
        })
    eff_tps = float(stats.get("eff_tok_s") or (tot_tok / e2e))
    prefill_ms = float(stats.get("prefill_ms") or 0.0)
    return {"items": results, "eff_tok_s": eff_tps, "prefill_ms": prefill_ms, "total_tokens": tot_tok, "e2e_s": e2e}
