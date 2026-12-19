# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, gc, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import is_non_jis_cjk_piece as _is_non_jis_cjk_piece, load_ja_samples as _load_ja_samples, load_anchor_samples as _load_anchor_samples, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
_CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")

def _build_sc_mask(tok, vocab_size: int) -> torch.Tensor:
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    enc = tok.fast.enc
    for tid in range(vocab_size):
        try:
            b = enc.decode_single_token_bytes(tid)
            s = b.decode("utf-8", errors="ignore")
            if _is_non_jis_cjk_piece(s): mask[tid] = True
        except Exception:
            continue
    return mask

def _find_hf_model_dir(repo: str, explicit_dir: str | None) -> Path:
    if explicit_dir:
        p = Path(explicit_dir)
        if p.exists(): return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo, cache_dir=str(HF_CACHE_DIR / "hub"), local_files_only=True))

def _load_head_tensors(hf_dir: Path, dev: str) -> dict[str, torch.Tensor]:
    want = {
        "model.hyper_connection_mixer.hc_norm.weight",
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        "lm_head.weight",
    }
    found: dict[str, torch.Tensor] = {}
    for sf in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                nk = k.replace("model.language_model.", "model.")
                if nk.startswith("language_model."): nk = nk[15:]
                if nk in want and nk not in found: found[nk] = f.get_tensor(k).to(dev, dtype=torch.bfloat16)
        if len(found) == len(want): break
    missing = want - set(found.keys())
    if missing: raise RuntimeError(f"Missing head tensors in {hf_dir}: {sorted(missing)}")
    return found

class Qwen4HiddenExtractor:
    def __init__(self, ama_path: Path, ple_path: Path | None, kv_bits: int = 4, max_ctx: int = 2048):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; run qwen4/qwen4_portable.py build first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        ok = self.lib.qwen4_init(
            str(ama_path).encode("utf-8"),
            str(ple_path).encode("utf-8") if ple_path and ple_path.exists() else None,
            int(kv_bits),
            int(max_ctx),
        )
        if not ok: raise RuntimeError(f"qwen4_init failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.V = int(info[2])
        self.hc = max(1, int(info[4]))
    def extract(self, ids: list[int]) -> np.ndarray:
        self.lib.qwen4_reset()
        arr = np.asarray(ids, dtype=np.int32)
        out = np.empty((len(ids), self.hc * self.H), dtype=np.uint16)
        rc = self.lib.qwen4_forward_hidden(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc < 0: raise RuntimeError(f"qwen4_forward_hidden failed: rc={rc}")
        return out.view(np.float16)
    def close(self):
        self.lib.qwen4_shutdown()

class LoRALinear(nn.Module):
    def __init__(self, base_w: torch.Tensor, rank: int, alpha: float):
        super().__init__()
        self.register_buffer("base_w", base_w)
        out_f, in_f = base_w.shape
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=base_w.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=base_w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
    def forward(self, x: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
        y = F.linear(x.to(self.base_w.dtype), self.base_w).float()
        if use_lora:
            xa = F.linear(x.float(), self.lora_A)
            y = y + self.scale * F.linear(xa, self.lora_B)
        return y

class Qwen4HeadLoRA(nn.Module):
    def __init__(self, tensors: dict[str, torch.Tensor], hc: int, H: int, rank: int, alpha: float, eps: float = 1e-6):
        super().__init__()
        self.hc = hc
        self.H = H
        self.eps = eps
        self.register_buffer("hc_norm_w", tensors["model.hyper_connection_mixer.hc_norm.weight"].float())
        self.gr_down = LoRALinear(tensors["model.hyper_connection_mixer.input_mix_weight_down.weight"], rank, alpha)
        self.gr_up = LoRALinear(tensors["model.hyper_connection_mixer.input_mix_weight_up.weight"], rank, alpha)
        self.lm_head = LoRALinear(tensors["lm_head.weight"], rank, alpha)
    def forward(self, h_stream: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
        M = h_stream.shape[0]
        hs = h_stream.float().view(M, self.hc, self.H)
        rms = torch.rsqrt(hs.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w_norm = (1.0 + self.hc_norm_w.view(1, self.hc, self.H))
        hn = (hs * rms * w_norm).view(M, self.hc * self.H)
        gd = self.gr_down(hn, use_lora=use_lora) * (1.0 / self.hc)
        gd = F.silu(gd)
        gu = self.gr_up(gd, use_lora=use_lora).view(M, self.hc, self.H)
        mixed = (torch.sigmoid(gu) * hn.view(M, self.hc, self.H)).sum(dim=1) * (1.0 / self.hc)
        return self.lm_head(mixed, use_lora=use_lora)

def main():
    ap = argparse.ArgumentParser(description="Train Qwen4-35B-A3B Japanese Head+GR LoRA (24GB RTX 4090)")
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-u4all-gptq.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--ja-jsonl", default=str(USER_DATA_DIR / "jp_stream_prefill.jsonl"))
    ap.add_argument("--anchor-jsonl", default=str(USER_DATA_DIR / "calib_3dom_hv2.jsonl"))
    ap.add_argument("--out-dir", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--max-ja-samples", type=int, default=800)
    ap.add_argument("--max-anchor-samples", type=int, default=120)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-toks", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lambda-sc", type=float, default=1.5)
    ap.add_argument("--lambda-kl", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from qwen4_server import Qwen4ServingTokenizer
    hf_dir = _find_hf_model_dir(args.repo, args.model_dir)
    tok = Qwen4ServingTokenizer(hf_dir)
    ja_rows = _load_ja_samples(Path(args.ja_jsonl), args.max_ja_samples, args.seed)
    anchor_rows = _load_anchor_samples(Path(args.anchor_jsonl), args.max_anchor_samples)
    print(f"[DATA] Loaded {len(ja_rows)} clean JP SFT pairs + {len(anchor_rows)} Code/Math anchors")
    t0 = time.perf_counter()
    ext = Qwen4HiddenExtractor(Path(args.ama), Path(args.ple) if args.ple else None, kv_bits=4, max_ctx=max(2048, args.max_seq_len + 64))
    H, V, hc = ext.H, ext.V, ext.hc
    ja_h_list, ja_y_list = [], []
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    for idx, (u, a) in enumerate(ja_rows, 1):
        pref_ids = tok.render_chat_ids([{"role": "user", "content": u}], enable_thinking=False)
        ans_ids = tok.tokenize_segment(a, allow_special=False) + [eos_id]
        full = (pref_ids + ans_ids)[: args.max_seq_len]
        ans_start = len(pref_ids)
        if len(full) <= ans_start + 2: continue
        h_all = ext.extract(full[:-1])
        sl_h = h_all[ans_start - 1 :].copy()
        sl_y = np.asarray(full[ans_start:], dtype=np.int32)
        ja_h_list.append(sl_h)
        ja_y_list.append(sl_y)
        if idx % 100 == 0 or idx == len(ja_rows):
            print(f"  [STAGE1-JA] {idx}/{len(ja_rows)} ({sum(len(y) for y in ja_y_list):,} target toks)")
    anc_h_list = []
    for txt in anchor_rows:
        ids = tok.tokenize_segment(txt, allow_special=False)[: args.max_seq_len]
        if len(ids) < 16: continue
        h_all = ext.extract(ids[:-1])
        step = max(1, len(h_all) // 64)
        anc_h_list.append(h_all[::step].copy())
    ext.close()
    del ext
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    ja_H = np.concatenate(ja_h_list, axis=0)
    ja_Y = np.concatenate(ja_y_list, axis=0)
    anc_H = np.concatenate(anc_h_list, axis=0) if anc_h_list else np.empty((0, hc * H), dtype=np.float16)
    print(f"[STAGE1 DONE] {time.perf_counter()-t0:.1f}s | JP toks={len(ja_Y):,} | Anchor toks={len(anc_H):,}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sc_mask = _build_sc_mask(tok, V).to(dev)
    print(f"[SC-MASK] Flagged {int(sc_mask.sum().item()):,} / {V:,} non-JIS CJK tokens")
    head_tensors = _load_head_tensors(hf_dir, dev)
    model = Qwen4HeadLoRA(head_tensors, hc=hc, H=H, rank=args.rank, alpha=args.alpha).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    n_ja = len(ja_Y)
    n_anc = len(anc_H)
    rng = np.random.default_rng(args.seed)
    t1 = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        lr_cur = args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, args.steps)))
        for pg in opt.param_groups: pg["lr"] = lr_cur
        idx_j = rng.integers(0, n_ja, size=min(args.batch_toks, n_ja))
        xh = torch.from_numpy(ja_H[idx_j]).to(dev)
        yb = torch.from_numpy(ja_Y[idx_j]).to(dev, dtype=torch.long)
        logits = model(xh, use_lora=True)
        loss_sft = F.cross_entropy(logits, yb)
        probs = F.softmax(logits, dim=-1)
        p_sc = probs[:, sc_mask].sum(dim=-1).clamp(max=1.0 - 1e-6)
        loss_sc = (-torch.log(1.0 - p_sc)).mean()
        loss_kl = torch.zeros((), device=dev)
        if n_anc > 0 and args.lambda_kl > 0.0:
            idx_a = rng.integers(0, n_anc, size=min(args.batch_toks // 2, n_anc))
            xa = torch.from_numpy(anc_H[idx_a]).to(dev)
            with torch.no_grad():
                base_lg = model(xa, use_lora=False)
                base_p = F.softmax(base_lg, dim=-1)
            cur_logp = F.log_softmax(model(xa, use_lora=True), dim=-1)
            loss_kl = F.kl_div(cur_logp, base_p, reduction="batchmean")
        loss = loss_sft + args.lambda_sc * loss_sc + args.lambda_kl * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(
                f"  [STEP {step:4d}/{args.steps}] lr={lr_cur:.2e} | "
                f"sft={loss_sft.item():.4f} | sc_ul={loss_sc.item():.5f} (mean_p_sc={p_sc.mean().item():.5f}) | kl={loss_kl.item():.5f}"
            )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {
        "base_model.model.model.hyper_connection_mixer.input_mix_weight_down.lora_A.weight": model.gr_down.lora_A.detach().to(torch.float16).cpu().contiguous(),
        "base_model.model.model.hyper_connection_mixer.input_mix_weight_down.lora_B.weight": model.gr_down.lora_B.detach().to(torch.float16).cpu().contiguous(),
        "base_model.model.model.hyper_connection_mixer.input_mix_weight_up.lora_A.weight": model.gr_up.lora_A.detach().to(torch.float16).cpu().contiguous(),
        "base_model.model.model.hyper_connection_mixer.input_mix_weight_up.lora_B.weight": model.gr_up.lora_B.detach().to(torch.float16).cpu().contiguous(),
        "base_model.model.lm_head.lora_A.weight": model.lm_head.lora_A.detach().to(torch.float16).cpu().contiguous(),
        "base_model.model.lm_head.lora_B.weight": model.lm_head.lora_B.detach().to(torch.float16).cpu().contiguous(),
    }
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    acfg = {
        "peft_type": "LORA",
        "r": int(args.rank),
        "lora_alpha": float(args.alpha),
        "use_rslora": False,
        "target_modules": ["input_mix_weight_down", "input_mix_weight_up", "lm_head"],
        "amaterasu_note": "Self-trained Qwen4-35B-A3B Japanese Head+GR LoRA (clean JP SFT + SC unlikelihood + Code/Math KL anchor)",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(acfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved PEFT LoRA ({time.perf_counter()-t1:.1f}s) -> {out_dir}")
if __name__ == "__main__": main()
