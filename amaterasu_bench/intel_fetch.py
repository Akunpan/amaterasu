import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

CACHE_DIR = Path(__file__).resolve().parent / "datasets" / "std_cache"
UA = {"User-Agent": "amaterasu-bench/1.0"}

def _download_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            wait = 2 * attempt
            print(f"  [retry {attempt}/{retries}] {e} -> {wait}s wait...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Download failed: {url} ({last_err})")

def _fetch_mmlu_pro_pool() -> List[dict]:
    parquet_url = "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet"
    try:
        import io
        import pyarrow.parquet as pq  # type: ignore
        print("[FETCH] MMLU-Pro via HF CDN Parquet (pyarrow)...", flush=True)
        raw = _download_bytes(parquet_url, timeout=90, retries=3)
        rows = pq.read_table(io.BytesIO(raw)).to_pylist()
        return [
            {
                "question_id": r.get("question_id"),
                "question": r["question"],
                "options": list(r["options"]),
                "answer": r["answer"],
                "category": r.get("category", "other"),
            }
            for r in rows
        ]
    except ImportError:
        pass
    except Exception as e:
        print(f"  [warn] parquet direct failed ({e}), trying fallback...", flush=True)

    try:
        from datasets import load_dataset  # type: ignore
        print("[FETCH] MMLU-Pro via datasets library...", flush=True)
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        return [
            {
                "question_id": r.get("question_id"),
                "question": r["question"],
                "options": list(r["options"]),
                "answer": r["answer"],
                "category": r.get("category", "other"),
            }
            for r in ds
        ]
    except ImportError:
        pass
    except Exception as e:
        print(f"  [warn] datasets lib failed ({e}), trying API fallback...", flush=True)

    print("[FETCH] MMLU-Pro via HF API (chunk=20, retry enabled)...", flush=True)
    pool: List[dict] = []
    for off in (0, 1500, 3500, 6000, 9000):
        q = urllib.parse.urlencode({
            "dataset": "TIGER-Lab/MMLU-Pro",
            "config": "default",
            "split": "test",
            "offset": off,
            "length": 20,
        })
        try:
            raw = _download_bytes(f"https://datasets-server.huggingface.co/rows?{q}", timeout=90, retries=4)
            data = json.loads(raw.decode("utf-8"))
            pool.extend(x["row"] for x in data.get("rows", []))
        except Exception as e:
            print(f"  [warn] offset={off} skipped: {e}", flush=True)
    if not pool:
        raise RuntimeError("MMLU-Pro の取得に失敗しました。`pip install pyarrow` を入れるとCDN直読みで数秒で通ります。")
    return pool

def _fetch_math500_pool() -> List[dict]:
    print("[FETCH] MATH-500 via HF CDN test.jsonl...", flush=True)
    url = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
    raw = _download_bytes(url, timeout=60, retries=3).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]

def _fetch_humaneval_pool() -> List[dict]:
    print("[FETCH] HumanEval via OpenAI official GitHub...", flush=True)
    url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
    raw = gzip.decompress(_download_bytes(url, timeout=60, retries=3)).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]

def load_or_fetch_datasets(n_mmlu: int, n_math: int, n_code: int) -> Dict[str, List[dict]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, List[dict]] = {}

    p_mmlu = CACHE_DIR / "mmlu_pro_pool.json"
    if p_mmlu.exists():
        pool = json.loads(p_mmlu.read_text(encoding="utf-8"))
    else:
        pool = _fetch_mmlu_pro_pool()
        p_mmlu.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")

    by_cat: Dict[str, List[dict]] = {}
    for row in pool:
        by_cat.setdefault(row.get("category", "other"), []).append(row)
    cats = sorted(by_cat.keys())
    picked, idx = [], 0
    while len(picked) < min(n_mmlu, len(pool)):
        progressed = False
        for c in cats:
            if idx < len(by_cat[c]) and len(picked) < n_mmlu:
                picked.append(by_cat[c][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    out["mmlu_pro"] = picked

    p_math = CACHE_DIR / "math500_pool.json"
    if p_math.exists():
        mpool = json.loads(p_math.read_text(encoding="utf-8"))
    else:
        mpool = _fetch_math500_pool()
        p_math.write_text(json.dumps(mpool, ensure_ascii=False), encoding="utf-8")

    by_lv: Dict[int, List[dict]] = {}
    for row in mpool:
        by_lv.setdefault(int(row.get("level", 3)), []).append(row)
    lvs = sorted(by_lv.keys())
    mpicked, idx = [], 0
    while len(mpicked) < min(n_math, len(mpool)):
        progressed = False
        for lv in lvs:
            if idx < len(by_lv[lv]) and len(mpicked) < n_math:
                mpicked.append(by_lv[lv][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    out["math500"] = mpicked

    p_code = CACHE_DIR / "humaneval_pool.json"
    if p_code.exists():
        cpool = json.loads(p_code.read_text(encoding="utf-8"))
    else:
        cpool = _fetch_humaneval_pool()
        p_code.write_text(json.dumps(cpool, ensure_ascii=False), encoding="utf-8")

    if n_code >= len(cpool):
        out["humaneval"] = cpool
    else:
        step = len(cpool) / max(1, n_code)
        out["humaneval"] = [cpool[int(i * step)] for i in range(n_code)]

    return out
