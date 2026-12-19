# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
from safetensors import safe_open
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
for _p in (str(QWEN4_DIR), str(ROOT_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from convert_qwen4_dflash2 import load_amadf2
from distill_qwen4_mtp import _load_hf_tensors
from eval_qwen4_dflash2_gate import DFlash2Reference, resolve_hf_dir

def stage1_binary_roundtrip(args: argparse.Namespace) -> None:
    print("[STAGE 1] Loading .amadf2 archive...", flush=True)
    header, tensors, meta = load_amadf2(args.amadf2, device="cpu", dequant_dtype="float32")
    expected_header = {
        "version": 1, "hidden_size": 2048, "intermediate_size": 6144,
        "num_layers": 5, "num_q_heads": 16, "num_kv_heads": 2,
        "head_dim": 128, "vocab_size": 248320, "block_size": 8,
        "sliding_window": 2048, "mask_token_id": 248077,
        "conv_kernel_size": 2, "conv_group_size": 16,
        "selector_rank": 256, "selector_top_k": 16,
        "num_aux_layers": 5,
    }
    for k, v in expected_header.items(): assert header[k] == v, f"Header mismatch: {k}={header[k]}, expected {v}"
    assert header["aux_layers"][:5] == [19, 23, 27, 31, 35], f"aux_layers={header['aux_layers']}"
    assert header["gpu_payload_offset"] % 4096 == 0, "gpu_payload_offset not aligned to 4096"
    assert header["host_payload_offset"] % 4096 == 0, "host_payload_offset not aligned to 4096"
    for desc in meta["gpu_descs"] + meta["host_descs"]:
        assert desc["data_off"] % 128 == 0, f"data_off {desc['data_off']} not aligned to 128"
        if desc["scale_off"] != 0: assert desc["scale_off"] % 128 == 0, f"scale_off {desc['scale_off']} not aligned to 128"
    print("[STAGE 1] Loading reference safetensors...", flush=True)
    ref_tensors = {}
    with safe_open(args.weights, framework="pt") as f:
        for key in f.keys(): ref_tensors[key] = f.get_tensor(key)
    assert len(tensors) == 81, f"Expected 81 tensors, got {len(tensors)}"
    assert set(tensors.keys()) == set(ref_tensors.keys()), "Tensor key sets differ"
    for k in tensors:
        assert tensors[k].shape == ref_tensors[k].shape, f"Shape mismatch for {k}"
        assert torch.isfinite(tensors[k]).all(), f"Non-finite values in {k}"
    rht_sims = []
    fp16_sims = []
    for desc in meta["gpu_descs"] + meta["host_descs"]:
        name = desc["name"]
        cos_sim = torch.nn.functional.cosine_similarity(tensors[name].flatten().double(), ref_tensors[name].flatten().double(), dim=0).item()
        if desc["dtype"] == 4: rht_sims.append(cos_sim)
        elif desc["dtype"] == 0: fp16_sims.append(cos_sim)
    min_rht = min(rht_sims) if rht_sims else 1.0
    mean_rht = sum(rht_sims) / len(rht_sims) if rht_sims else 1.0
    min_fp16 = min(fp16_sims) if fp16_sims else 1.0
    mean_fp16 = sum(fp16_sims) / len(fp16_sims) if fp16_sims else 1.0
    print(f"[STAGE 1] RHT-INT4 ({len(rht_sims)}): min={min_rht:.6f}, mean={mean_rht:.6f}", flush=True)
    print(f"[STAGE 1] FP16     ({len(fp16_sims)}): min={min_fp16:.6f}, mean={mean_fp16:.6f}", flush=True)
    assert min_rht > 0.990, f"RHT-INT4 min cosine sim {min_rht} <= 0.990"
    assert min_fp16 > 0.9999, f"FP16 min cosine sim {min_fp16} <= 0.9999"
    print("[STAGE 1] PASSED", flush=True)

@torch.no_grad()
def stage2_gate_parity(args: argparse.Namespace) -> None:
    dev = "cpu"
    if args.device == "auto":
        if torch.cuda.is_available():
            free_vram_gb = torch.cuda.mem_get_info()[0] / (1024 ** 3)
            print(f"[STAGE 2] Free VRAM: {free_vram_gb:.2f} GB", flush=True)
            if free_vram_gb >= 4.0: dev = "cuda"
        else: print("[STAGE 2] CUDA not available, using CPU", flush=True)
    elif args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available"
        dev = "cuda"
    print(f"[STAGE 2] Using device: {dev}", flush=True)
    print("[STAGE 2] Loading gate cache...", flush=True)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    records = cache["records"]
    hf_dir = resolve_hf_dir(args.model_dir)
    print(f"[STAGE 2] HF dir: {hf_dir}", flush=True)
    hf_tensors = _load_hf_tensors(hf_dir, args.lora, dev)
    embed_w = hf_tensors.pop("model.embed_tokens.weight").to(torch.bfloat16)
    lm_head_w = hf_tensors.pop("lm_head.weight").to(torch.bfloat16)
    hf_tensors.clear()
    if dev == "cuda": torch.cuda.empty_cache()
    print("[STAGE 2] Loading .amadf2 (dequant -> bfloat16 activations)...", flush=True)
    _, tensors, _ = load_amadf2(args.amadf2, device=dev, dequant_dtype="float32")
    for k in list(tensors.keys()): tensors[k] = tensors[k].to(torch.bfloat16)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    model = DFlash2Reference(cfg, tensors, torch.device(dev))
    ctx_off, s_slice, b_causal = 1, "1:8", True
    by_dom: dict[str, dict] = {}
    for idx, rec in enumerate(records, 1):
        dom = rec["domain"]
        d = by_dom.setdefault(dom, {
            "seqs": 0,
            "base_steps": 0, "base_toks": 0, "base_hits": [0] * 7,
            "sel_steps": 0, "sel_toks": 0, "sel_hits": [0] * 7,
        })
        d["seqs"] += 1
        ids = rec["ids"].to(dev, dtype=torch.long)
        aux_flat = rec["aux"].to(dev, dtype=torch.bfloat16).reshape(ids.shape[0], -1)
        _, kv_layers = model.project_context(aux_flat)
        p_len = int(rec["prompt_len"])
        mask_id = model.mask_token_id
        for mode in ("base", "sel"):
            pos = p_len
            while pos < ids.shape[0] - 1:
                ctx_len = pos + ctx_off
                blk_ids = torch.full((8,), mask_id, device=dev, dtype=torch.long)
                blk_ids[0] = ids[pos]
                pos_blk = torch.arange(pos, pos + 8, device=dev, dtype=torch.long)
                h_out = model.forward_block(embed_w[blk_ids], kv_layers, ctx_len, pos_blk, block_causal=b_causal)
                h_slots = h_out[1:8] if s_slice == "1:8" else h_out[0:7]
                b_toks, s_toks = model.select_path_greedy(h_slots, lm_head_w, int(ids[pos].item()))
                draft = b_toks if mode == "base" else s_toks
                rem = min(7, int(ids.shape[0]) - 1 - pos)
                tgt = ids[pos + 1: pos + 1 + rem].tolist()
                acc = 0
                for j in range(rem):
                    if draft[j] == tgt[j]:
                        acc += 1
                        d[f"{mode}_hits"][j] += 1
                    else: break
                d[f"{mode}_steps"] += 1
                step_toks = min(acc + 1, int(ids.shape[0]) - pos)
                d[f"{mode}_toks"] += step_toks
                pos += step_toks
        if idx % 4 == 0 or idx == len(records): print(f"  [EVAL {idx:2d}/{len(records)}] dom={dom} done", flush=True)
    summary = {"domains": {}}
    all_b_steps = all_b_toks = all_s_steps = all_s_toks = 0
    all_b_hits = [0] * 7
    all_s_hits = [0] * 7
    print("\n=== AMADF2 OFFLINE GATE SUMMARY (GREEDY WALK) ===", flush=True)
    for dom in ("jp", "code", "math"):
        if dom not in by_dom: continue
        d = by_dom[dom]
        al_b = d["base_toks"] / max(1, d["base_steps"])
        al_s = d["sel_toks"] / max(1, d["sel_steps"])
        pct_b = [round(100.0 * d["base_hits"][j] / max(1, d["base_steps"]), 1) for j in range(7)]
        pct_s = [round(100.0 * d["sel_hits"][j] / max(1, d["sel_steps"]), 1) for j in range(7)]
        summary["domains"][dom] = {
            "seqs": d["seqs"],
            "base_AL": round(al_b, 3), "base_steps": d["base_steps"], "base_slot_pct": pct_b,
            "sel_AL": round(al_s, 3), "sel_steps": d["sel_steps"], "sel_slot_pct": pct_s,
        }
        all_b_steps += d["base_steps"]; all_b_toks += d["base_toks"]
        all_s_steps += d["sel_steps"]; all_s_toks += d["sel_toks"]
        for j in range(7):
            all_b_hits[j] += d["base_hits"][j]
            all_s_hits[j] += d["sel_hits"][j]
        print(f"  [{dom.upper():<4}] Base AL={al_b:.3f} slot%={pct_b}", flush=True)
        print(f"         Sel  AL={al_s:.3f} slot%={pct_s}", flush=True)
    ov_b = all_b_toks / max(1, all_b_steps)
    ov_s = all_s_toks / max(1, all_s_steps)
    ov_pct_b = [round(100.0 * all_b_hits[j] / max(1, all_b_steps), 1) for j in range(7)]
    ov_pct_s = [round(100.0 * all_s_hits[j] / max(1, all_s_steps), 1) for j in range(7)]
    print(f"  [ALL ] Base AL={ov_b:.3f} slot%={ov_pct_b}", flush=True)
    print(f"         Sel  AL={ov_s:.3f} slot%={ov_pct_s}", flush=True)
    assert summary["domains"]["code"]["sel_AL"] >= 3.40, f"Code sel_AL {summary['domains']['code']['sel_AL']} < 3.40"
    assert summary["domains"]["math"]["sel_AL"] >= 4.65, f"Math sel_AL {summary['domains']['math']['sel_AL']} < 4.65"
    assert summary["domains"]["jp"]["sel_AL"] >= 2.05, f"JP sel_AL {summary['domains']['jp']['sel_AL']} < 2.05"
    print("[STAGE 2] PASSED", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser(description="Test .amadf2 archive parity")
    ap.add_argument("--amadf2", default=str(ROOT_DIR / "workspace" / "models" / "qwen4-35b-a3b-ja-dflash2.amadf2"))
    ap.add_argument("--weights", default=str(ROOT_DIR / "workspace" / "userdata" / "dflash2_ja_warmstart.safetensors"))
    ap.add_argument("--config", default=str(ROOT_DIR / "workspace" / "models" / "qwen4-35b-a3b-dflash2" / "config.json"))
    ap.add_argument("--cache", default=str(ROOT_DIR / "workspace" / "userdata" / "dflash2_gate_cache.pt"))
    ap.add_argument("--lora", default=str(ROOT_DIR / "workspace" / "userdata" / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--no-eval-gate", action="store_true")
    args = ap.parse_args()
    stage1_binary_roundtrip(args)
    if not args.no_eval_gate: stage2_gate_parity(args)
    else: print("[STAGE 2] SKIPPED (--no-eval-gate)", flush=True)
if __name__ == "__main__": main()
