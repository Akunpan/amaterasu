from __future__ import annotations
import argparse, json, struct, sys
from collections import Counter
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
for p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if p not in sys.path: sys.path.insert(0, p)

def main() -> None:
    import numpy as np
    import torch
    from safetensors import safe_open
    from qwen4_portable import _attach_lora_merger, _norm_key, make_rht_matrix, quant_rht_i4
    from qwen4_server import Qwen4ServingTokenizer
    ap = argparse.ArgumentParser(description="Build Qwen4-native JA-LoRA RHT-INT4 Shortlist")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--vocab-size", type=int, default=24576)
    ap.add_argument("--base-shortlist", default=str(USER_DATA_DIR / "qwen4_shortlist_mix_20k_i4.bin"))
    ap.add_argument("--ja-jsonl", default=str(USER_DATA_DIR / "jp_stream_prefill.jsonl"))
    ap.add_argument("--calib-jsonl", default=str(USER_DATA_DIR / "calib_3dom_hv2.jsonl"))
    ap.add_argument("--out", default=str(USER_DATA_DIR / "qwen4_shortlist_ja_lora_24k_i4.bin"))
    args = ap.parse_args()
    vs_target = int(args.vocab_size)
    assert 1024 <= vs_target <= 65536 and (vs_target % 64) == 0, f"Invalid vocab_size={vs_target}"
    if args.model_dir: md = Path(args.model_dir)
    else:
        snaps = [d for d in sorted((HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots").glob("*")) if (d / "config.json").exists()]
        if not snaps: raise FileNotFoundError("Pass --model-dir to Qwen4 HF snapshot")
        md = snaps[-1]
    tok = Qwen4ServingTokenizer(md)
    rcfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    cfg = {**rcfg, **rcfg.get("text_config", {})}
    V_full = int(cfg.get("vocab_size", 248320))
    ja_c: Counter[int] = Counter()
    cm_c: Counter[int] = Counter()
    ja_path = Path(args.ja_jsonl)
    if ja_path.exists():
        with ja_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                a = str(o.get("assistant") or "")
                if a: ja_c.update(tok.tokenize_segment(a, allow_special=False))
    calib_path = Path(args.calib_jsonl)
    if calib_path.exists():
        with calib_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                a = str(o.get("assistant") or o.get("text") or "")
                if not a: continue
                ids = tok.tokenize_segment(a, allow_special=False)
                if str(o.get("domain") or "").lower() == "jp": ja_c.update(ids)
                else: cm_c.update(ids)
    ja_tot = max(1, sum(ja_c.values()))
    cm_tot = max(1, sum(cm_c.values()))
    scores: dict[int, float] = {}
    for tid, cnt in ja_c.items():
        if 0 <= tid < V_full: scores[tid] = scores.get(tid, 0.0) + (2.0 * cnt) / ja_tot
    for tid, cnt in cm_c.items():
        if 0 <= tid < V_full: scores[tid] = scores.get(tid, 0.0) + (1.0 * cnt) / cm_tot
    essential_names = (
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|im_start|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    )
    selected: set[int] = set()
    for sp in essential_names:
        tid = tok.special_to_id.get(sp)
        if tid is not None and 0 <= int(tid) < V_full: selected.add(int(tid))
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    for tid, _ in ranked:
        if len(selected) >= vs_target: break
        selected.add(tid)
    base_sl = Path(args.base_shortlist)
    if base_sl.exists() and len(selected) < vs_target:
        raw = base_sl.read_bytes()
        if len(raw) >= 32 and raw[:8] == b"E4SLI400":
            bvs = struct.unpack("<I", raw[8:12])[0]
            bids = np.frombuffer(raw, dtype=np.int32, count=bvs, offset=32).tolist()
            for tid in bids:
                if len(selected) >= vs_target: break
                if 0 <= int(tid) < V_full: selected.add(int(tid))
    for tid in range(V_full):
        if len(selected) >= vs_target: break
        selected.add(tid)
    ids_np = np.array(sorted(selected)[:vs_target], dtype=np.int32)
    ids_set = set(ids_np.tolist())
    ja_cov = 100.0 * sum(cnt for tid, cnt in ja_c.items() if tid in ids_set) / ja_tot
    cm_cov = 100.0 * sum(cnt for tid, cnt in cm_c.items() if tid in ids_set) / cm_tot
    print(f"[SHORTLIST COVERAGE] V_s={vs_target} | JA={ja_cov:.2f}% | CodeMath={cm_cov:.2f}%")
    lm_loc: tuple[Path, str] | None = None
    for sf in sorted(md.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if _norm_key(k) == "lm_head.weight":
                    lm_loc = (sf, k)
                    break
        if lm_loc is not None: break
    if lm_loc is None: raise RuntimeError(f"lm_head.weight not found in {md}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    def lt_lm(_nk: str):
        sf_p, ok_k = lm_loc
        with safe_open(str(sf_p), framework="pt", device=dev) as f:
            return f.get_tensor(ok_k)
    lt_lm, _ = _attach_lora_merger(lt_lm, args.lora, float(args.lora_scale), dev)
    lm_t = lt_lm("lm_head.weight").cpu()
    ids_t = torch.from_numpy(ids_np.astype(np.int64))
    w_sub = lm_t[ids_t].contiguous()
    del lm_t
    _, K = w_sub.shape
    H512 = make_rht_matrix(512, dev) if (K % 1024) != 0 else None
    H1024 = make_rht_matrix(1024, dev) if (K % 1024) == 0 else None
    _, _, db, sb = quant_rht_i4(w_sub, H512, H1024, dev)
    del w_sub
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(struct.pack("<8sIIQQ", b"E4SLI400", vs_target, K, len(db), len(sb)))
        f.write(ids_np.astype("<i4").tobytes())
        f.write(db)
        f.write(sb)
    tot_mb = (32 + len(ids_np) * 4 + len(db) + len(sb)) / (1024.0 * 1024.0)
    print(f"[QWEN4 JA SHORTLIST] Saved -> {out_p} (V_s={vs_target} K={K} | {tot_mb:.2f} MB RHT-INT4 L2-CA)")
if __name__ == "__main__": main()
