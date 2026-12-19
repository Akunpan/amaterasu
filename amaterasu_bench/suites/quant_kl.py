"""
RTX 4090 (24GB) + CPU RAM オフロード対応の BF16 参照キャッシュ生成＆KL検証。
必要パッケージ: pip install torch transformers safetensors numpy requests
"""
import json
from pathlib import Path
from typing import Dict
import numpy as np

def build_bf16_ref(model_id: str, prompts_jsonl: Path, out_dir: Path, top_k: int = 512):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    first_dev = next(model.parameters()).device

    samples = [
        json.loads(line)
        for line in prompts_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tensors = {}
    meta = []

    for idx, s in enumerate(samples):
        ids = tok(s["prompt"], return_tensors="pt").input_ids
        with torch.no_grad():
            logits = model(ids.to(first_dev)).logits[0, :-1].float().cpu()
        lse = torch.logsumexp(logits, dim=-1)
        top_vals, top_ids = torch.topk(logits, k=top_k, dim=-1)
        p = f"s{idx}"
        tensors[f"{p}_input_ids"] = ids[0].to(torch.int32).cpu()
        tensors[f"{p}_lse"] = lse.to(torch.float32)
        tensors[f"{p}_top_ids"] = top_ids.to(torch.int32)
        tensors[f"{p}_top_vals"] = top_vals.to(torch.float32)
        meta.append({"id": p, "domain": s.get("domain", "general"), "len": int(ids.shape[1])})

    save_file(tensors, str(out_dir / "ref_logits.safetensors"))
    (out_dir / "meta.json").write_text(
        json.dumps({"model_id": model_id, "samples": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[KL-REF] Saved {len(meta)} samples to {out_dir}")

def compute_kl_metrics(
    ref_lse: np.ndarray,
    ref_top_ids: np.ndarray,
    ref_top_vals: np.ndarray,
    q_lse: np.ndarray,
    q_vals: np.ndarray,
    q_argmax: np.ndarray,
) -> Dict[str, float]:
    eps = 1e-12
    log_p = ref_top_vals - ref_lse[:, None]
    log_q = q_vals - q_lse[:, None]
    p, q = np.exp(log_p), np.exp(log_q)
    p_tail = np.clip(1.0 - p.sum(axis=-1), eps, 1.0)
    q_tail = np.clip(1.0 - q.sum(axis=-1), eps, 1.0)
    kl = np.maximum(np.sum(p * (log_p - log_q), axis=-1) + p_tail * np.log(p_tail / q_tail), 0.0)
    qtr = max(1, len(kl) // 4)
    return {
        "kl_mean": float(np.mean(kl)),
        "kl_p99": float(np.percentile(kl, 99)),
        "late_early_ratio": float(np.mean(kl[-qtr:]) / max(np.mean(kl[:qtr]), 1e-6)),
        "top1_agree": float(np.mean(q_argmax == ref_top_ids[:, 0])),
    }
