import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from core.schema import BenchRun, TaskMetric

def stream_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 160,
    temperature: float = 0.0,
    api_key: str = "EMPTY",
) -> Tuple[str, float, float, int, dict]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t = None
    chunks = []
    usage = {}
    x_metrics = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "x_engine_metrics" in obj:
                x_metrics = obj["x_engine_metrics"]

            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                content = delta.get("content") or delta.get("reasoning_content") or ""
                if content:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(content)

    t1 = time.perf_counter()
    text = "".join(chunks)
    ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
    gen_sec = max(1e-6, t1 - (first_tok_t or t0))
    completion_tokens = int(usage.get("completion_tokens") or max(1, len(chunks)))
    tok_s = completion_tokens / gen_sec
    return text, ttft_ms, tok_s, completion_tokens, x_metrics

def run_openai_suite(
    base_url: str,
    model: str,
    prompts_jsonl: Path,
    engine_name: str = "openai-compat",
    gpu: str = "RTX 4090",
    tag: str = "oss",
) -> BenchRun:
    now = datetime.now()
    run = BenchRun(
        run_id=now.strftime("oss_%Y%m%d_%H%M%S"),
        timestamp=now.isoformat(timespec="seconds"),
        engine=engine_name,
        model=model,
        gpu=gpu,
        tag=tag,
    )

    samples = [
        json.loads(line)
        for line in prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    brain_hits = 0
    brain_total = 0

    for s in samples:
        text, ttft_ms, tok_s, n_tok, xm = stream_chat_completion(
            base_url=base_url,
            model=model,
            prompt=s["prompt"],
            max_tokens=int(s.get("max_tokens", 160)),
            temperature=0.0,
        )

        b_score = None
        if "expect_regex" in s:
            brain_total += 1
            hit = bool(re.search(s["expect_regex"], text, re.IGNORECASE | re.DOTALL))
            b_score = 1.0 if hit else 0.0
            brain_hits += int(hit)

        tau = xm.get("tau")
        hist = xm.get("hist", [])
        zero_r = (hist[0] / sum(hist)) if (hist and sum(hist) > 0) else None

        run.tasks.append(
            TaskMetric(
                task_name=s["id"],
                domain=s.get("domain", "general"),
                mode="API-Stream",
                tok_s=round(tok_s, 2),
                ttft_ms=round(ttft_ms, 1),
                tpot_ms=round(1000.0 / max(tok_s, 1e-6), 2),
                tau=tau,
                hist=hist,
                zero_accept_rate=zero_r,
                brain_score=b_score,
            )
        )

    if brain_total > 0:
        acc = brain_hits / brain_total * 100.0
        run.diagnostics.append(f"[BRAIN-SANITY] 簡易頭脳チェック: {brain_hits}/{brain_total} ({acc:.1f}%)")
    return run
