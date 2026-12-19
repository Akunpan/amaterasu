# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, gc, json, math, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import load_qwen4_dll
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
BIN_DIR = ROOT_DIR / "workspace" / "bin"
MODELS_DIR = ROOT_DIR / "workspace" / "models"
HF_CACHE_DIR = ROOT_DIR / "workspace" / "hf_cache"
USERDATA_DIR = ROOT_DIR / "workspace" / "userdata"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from amaterasu_portable import _bpe_bd  # noqa: E402
from qwen4_portable import (  # noqa: E402
    _attach_lora_merger,
    _norm_key,
    _norm_lora_spec,
    _verify_gptq_meta,
    apply_rht_to_weight,
    make_rht_matrix,
    quant_rht_i4,
)
from scripts.build_i3_gptq import build_hessian_cholesky, make_pack_shf  # noqa: E402
from scripts.measure_mlp_int3_sensitivity import compute_metrics  # noqa: E402
from verify_qwen4_parity import (  # noqa: E402
    RefAttention,
    RefGatedDeltaNet,
    RefGatedResidual,
    RefNGramEmbedding,
    RefRMSNorm,
    RefRMSNormGated,
    apply_rope_partial,
)
_QWEN_PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

class Qwen4FastTokenizer:
    def __init__(self, model_dir: Path):
        import tiktoken
        tok_json = model_dir / "tokenizer-compat" / "tokenizer.json"
        if not tok_json.exists(): tok_json = model_dir / "tokenizer.json"
        if not tok_json.exists():
            raise FileNotFoundError(f"Neither tokenizer-compat/tokenizer.json nor tokenizer.json found in {model_dir}")
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        bd = _bpe_bd()
        vocab = tj.get("model", {}).get("vocab", {})
        bytes_to_id: dict[bytes, int] = {}
        for ks, tid in vocab.items():
            b = bytes(bd[c] for c in ks) if all(c in bd for c in ks) else ks.encode("utf-8")
            if b not in bytes_to_id: bytes_to_id[b] = int(tid)
        merges = tj.get("model", {}).get("merges", [])
        if merges:
            rank_dict: dict[bytes, int] = {bytes([i]): i for i in range(256)}
            for r_idx, m in enumerate(merges):
                if isinstance(m, str): p0, p1 = m.split(" ", 1)
                else: p0, p1 = m[0], m[1]
                ks = p0 + p1
                b = bytes(bd[c] for c in ks) if all(c in bd for c in ks) else ks.encode("utf-8")
                if b not in rank_dict: rank_dict[b] = 256 + r_idx
            self.rank_to_id: dict[int, int] | None = {rk: bytes_to_id[b] for b, rk in rank_dict.items() if b in bytes_to_id}
            max_rk = 256 + len(merges)
        else:
            rank_dict = bytes_to_id
            self.rank_to_id = None
            max_rk = 0
        specials: dict[str, int] = {}
        self.special_id_remap: dict[int, int] = {}
        for ad in tj.get("added_tokens", []):
            content = ad.get("content", "")
            tid = ad.get("id", -1)
            if content and tid >= 0:
                if self.rank_to_id is not None:
                    sp_rk = max_rk + len(specials)
                    specials[content] = sp_rk
                    self.special_id_remap[sp_rk] = int(tid)
                else: specials[content] = int(tid)
        self.enc = tiktoken.Encoding(name="qwen4_bpe", pat_str=_QWEN_PAT, mergeable_ranks=rank_dict, special_tokens=specials)
    def encode(self, text: str) -> np.ndarray:
        raw = self.enc.encode(text, allowed_special="all")
        if self.rank_to_id is not None: raw = [self.special_id_remap.get(x, self.rank_to_id.get(x, x)) for x in raw]
        return np.array(raw, dtype=np.int32)

class Qwen4EvalDLL:
    def __init__(self, ama_path: Path, ple_path: Path | None = None, kv_bits: int = 16, max_ctx_cap: int = 2048):
        dll_path = BIN_DIR / "amaterasu_qwen4.dll"
        if hasattr(os, "add_dll_directory"): os.add_dll_directory(str(BIN_DIR))
        lib = load_qwen4_dll(str(dll_path))
        self.lib = lib
        ok = lib.qwen4_init(str(ama_path).encode("utf-8"), str(ple_path).encode("utf-8") if ple_path else None, int(kv_bits), int(max_ctx_cap))
        if ok != 1: raise RuntimeError(f"qwen4_init failed for {ama_path}")
    def info(self) -> list[int]:
        arr = (ctypes.c_int32 * 12)()
        assert self.lib.qwen4_get_info(arr) == 1
        return [int(arr[i]) for i in range(12)]
    def reset(self):
        self.lib.qwen4_reset()
    def prefill_top16_nll(self, tok_ids: np.ndarray, logits_start: int) -> tuple[np.ndarray, np.ndarray, float, int]:
        n_toks = int(len(tok_ids))
        cnt = n_toks - int(logits_start)
        ids_arr = np.ascontiguousarray(tok_ids, dtype=np.int32)
        t_ids = np.empty((cnt, 16), dtype=np.int32)
        t_vals = np.empty((cnt, 16), dtype=np.float32)
        nll_s = ctypes.c_double(0.0)
        nll_c = ctypes.c_int32(0)
        rc = self.lib.qwen4_prefill_top16(
            ids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_toks,
            int(logits_start),
            t_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(nll_s),
            ctypes.byref(nll_c),
        )
        if rc != n_toks: raise RuntimeError(f"qwen4_prefill_top16 failed: rc={rc}, n_toks={n_toks}")
        return t_ids, t_vals, float(nll_s.value), int(nll_c.value)
    def close(self):
        self.lib.qwen4_shutdown()

def rht_signs(K: int, dev: str) -> torch.Tensor:
    ks = torch.arange(K, device=dev, dtype=torch.int64)
    h = (ks * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return torch.where((h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)

def pack_i4(Q_s: torch.Tensor, Sc: torch.Tensor, shf: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    N, K = Q_s.shape
    q = (Q_s.to(torch.int32) + 8).view(N, K // 8, 8)
    pu32 = (
        torch.sum(q[..., 0::2] << shf, dim=-1, dtype=torch.int32)
        | torch.sum(q[..., 1::2] << (shf + 4), dim=-1, dtype=torch.int32)
    ).to(torch.uint32).contiguous()
    return pu32.cpu().numpy(), Sc.to(torch.float16).contiguous().cpu().numpy()

def best_i3_scale_hess_batched(w_blk: torch.Tensor, h_diag_blk: torch.Tensor) -> torch.Tensor:
    am = w_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    best_err = torch.full_like(am, float("inf"))
    best_sc = am / 3.5
    hd = h_diag_blk.unsqueeze(1)
    for r in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58):
        cs = ((am * r) / 3.5).to(torch.float16).to(torch.float32).clamp(min=1e-6)
        q = torch.round(w_blk / cs).clamp(-4.0, 3.0)
        err = (((w_blk - q * cs) ** 2) * hd).sum(dim=-1, keepdim=True)
        m = err < best_err
        best_err = torch.where(m, err, best_err)
        best_sc = torch.where(m, cs, best_sc)
    return best_sc.to(torch.float16)

@torch.no_grad()
def gptq_rht_i3_batched(
    W_bf: torch.Tensor,
    U: torch.Tensor,
    h_diag: torch.Tensor,
    H_mat: torch.Tensor,
    block_size: int,
    shf: torch.Tensor,
    signs: torch.Tensor,
    bs: int = 64,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    Ec, N, K = W_bf.shape
    W = ((W_bf.float() * signs.unsqueeze(0)).view(Ec, N, K // block_size, block_size) @ H_mat).view(Ec, N, K).clone()
    Q_s = torch.empty((Ec, N, K), device=W.device, dtype=torch.int8)
    Sc = torch.empty((Ec, N, K // bs), device=W.device, dtype=torch.float16)
    for c0 in range(0, K, bs):
        c1 = c0 + bs
        blk = c0 // bs
        W_blk = W[:, :, c0:c1]
        sc16 = best_i3_scale_hess_batched(W_blk, h_diag[:, c0:c1])
        Sc[:, :, blk] = sc16.squeeze(-1)
        sc = sc16.float()
        inv_sc = 1.0 / sc
        U_blk = U[:, c0:c1, c0:c1]
        inv_u = 1.0 / torch.diagonal(U_blk, dim1=-2, dim2=-1)
        Err = torch.empty((Ec, N, bs), device=W.device, dtype=torch.float32)
        for j in range(bs):
            w_j = W_blk[:, :, j]
            q_j = torch.round(w_j * inv_sc.squeeze(-1)).clamp(-4.0, 3.0)
            Q_s[:, :, c0 + j] = q_j.to(torch.int8)
            err_j = (w_j - q_j * sc.squeeze(-1)) * inv_u[:, j : j + 1]
            Err[:, :, j] = err_j
            if j + 1 < bs:
                W_blk[:, :, j + 1 :].baddbmm_(err_j.unsqueeze(-1), U_blk[:, j : j + 1, j + 1 :], beta=1.0, alpha=-1.0)
        if c1 < K: W[:, :, c1:].baddbmm_(Err, U[:, c0:c1, c1:], beta=1.0, alpha=-1.0)
    W_q_rot = Q_s.float().view(Ec, N, K // bs, bs) * Sc.float().unsqueeze(-1)
    W_rec = ((W_q_rot.view(Ec, N, K // block_size, block_size) @ H_mat.T).view(Ec, N, K) * signs.unsqueeze(0)).to(W_bf.dtype)
    q = (Q_s.to(torch.int32) + 4).view(Ec, N, K // 64, 4, 16)
    e0, o0, e1, o1 = q[..., 0:8:2], q[..., 1:8:2], q[..., 8:16:2], q[..., 9:16:2]
    lo_b = (e0 & 3) | ((o0 & 3) << 2) | ((e1 & 3) << 4) | ((o1 & 3) << 6)
    lo_u32 = torch.sum(lo_b << shf, dim=-1, dtype=torch.int32).view(Ec, N, (K // 64) * 4)
    hi_b = torch.sum(((e0 >> 2) | ((o0 >> 2) << 1) | ((e1 >> 2) << 2) | ((o1 >> 2) << 3)) << shf, dim=-1, dtype=torch.int32)
    hi_u32 = (hi_b[..., 0::2] | (hi_b[..., 1::2] << 4)).view(Ec, N, (K // 64) * 2)
    pu32 = torch.cat([lo_u32, hi_u32], dim=-1).to(torch.uint32).contiguous()
    return pu32.cpu().numpy(), Sc.contiguous().cpu().numpy(), W_rec

def best_i4_scale_hess_batched(w_blk: torch.Tensor, h_diag_blk: torch.Tensor) -> torch.Tensor:
    am = w_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    best_err = torch.full_like(am, float("inf"))
    best_sc = am / 7.0
    hd = h_diag_blk.unsqueeze(1)
    for r in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72):
        cs = ((am * r) / 7.0).to(torch.float16).to(torch.float32).clamp(min=1e-6)
        q = torch.round(w_blk / cs).clamp(-8.0, 7.0)
        err = (((w_blk - q * cs) ** 2) * hd).sum(dim=-1, keepdim=True)
        m = err < best_err
        best_err = torch.where(m, err, best_err)
        best_sc = torch.where(m, cs, best_sc)
    return best_sc.to(torch.float16)

def build_hessian_cholesky_batched(H_batch: torch.Tensor, damp_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    Ec, K, _ = H_batch.shape
    dev = H_batch.device
    H = 0.5 * (H_batch + H_batch.transpose(-1, -2))
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dmean = diag.mean(dim=-1)
    valid = dmean > 1e-10
    dmean_safe = torch.where(valid, dmean, torch.ones_like(dmean)).view(Ec, 1, 1)
    H = H / dmean_safe
    h_diag = torch.where(valid.unsqueeze(-1), torch.diagonal(H, dim1=-2, dim2=-1).clamp(min=1e-6), torch.ones((Ec, K), device=dev))
    idx = torch.arange(K, device=dev)
    U_out = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0).expand(Ec, K, K).clone()
    todo = valid.nonzero(as_tuple=False).squeeze(-1)
    if todo.numel() == 0: return U_out, h_diag
    for mult in (1.0, 2.0, 5.0, 10.0, 25.0):
        if todo.numel() == 0: break
        Hd = H[todo].clone()
        Hd[:, idx, idx] += (damp_vec[todo] * mult).unsqueeze(-1)
        try:
            L = torch.linalg.cholesky(Hd)
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.transpose(-1, -2))
            U_c = torch.linalg.cholesky(Hinv, upper=True)
            U_out[todo] = U_c
            todo = torch.empty(0, device=dev, dtype=torch.long)
            break
        except RuntimeError:
            rem = []
            for ii in range(todo.numel()):
                ei = int(todo[ii].item())
                try:
                    L1 = torch.linalg.cholesky(Hd[ii])
                    Hi1 = torch.cholesky_inverse(L1)
                    Hi1 = 0.5 * (Hi1 + Hi1.transpose(-1, -2))
                    U_out[ei] = torch.linalg.cholesky(Hi1, upper=True)
                except RuntimeError:
                    rem.append(ei)
            todo = torch.tensor(rem, device=dev, dtype=torch.long) if rem else torch.empty(0, device=dev, dtype=torch.long)
    return U_out.contiguous(), h_diag

@torch.no_grad()
def gptq_rht_i4_batched(
    W_bf: torch.Tensor,
    U: torch.Tensor,
    h_diag: torch.Tensor,
    H_mat: torch.Tensor,
    block_size: int,
    shf: torch.Tensor,
    signs: torch.Tensor,
    bs: int = 64,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    Ec, N, K = W_bf.shape
    W = ((W_bf.float() * signs.unsqueeze(0)).view(Ec, N, K // block_size, block_size) @ H_mat).view(Ec, N, K).clone()
    Q_s = torch.empty((Ec, N, K), device=W.device, dtype=torch.int8)
    Sc = torch.empty((Ec, N, K // bs), device=W.device, dtype=torch.float16)
    for c0 in range(0, K, bs):
        c1 = c0 + bs
        blk = c0 // bs
        W_blk = W[:, :, c0:c1]
        sc16 = best_i4_scale_hess_batched(W_blk, h_diag[:, c0:c1])
        Sc[:, :, blk] = sc16.squeeze(-1)
        sc = sc16.float()
        inv_sc = 1.0 / sc
        U_blk = U[:, c0:c1, c0:c1]
        inv_u = 1.0 / torch.diagonal(U_blk, dim1=-2, dim2=-1)
        Err = torch.empty((Ec, N, bs), device=W.device, dtype=torch.float32)
        for j in range(bs):
            w_j = W_blk[:, :, j]
            q_j = torch.round(w_j * inv_sc.squeeze(-1)).clamp(-8.0, 7.0)
            Q_s[:, :, c0 + j] = q_j.to(torch.int8)
            err_j = (w_j - q_j * sc.squeeze(-1)) * inv_u[:, j : j + 1]
            Err[:, :, j] = err_j
            if j + 1 < bs:
                W_blk[:, :, j + 1 :].baddbmm_(err_j.unsqueeze(-1), U_blk[:, j : j + 1, j + 1 :], beta=1.0, alpha=-1.0)
        if c1 < K: W[:, :, c1:].baddbmm_(Err, U[:, c0:c1, c1:], beta=1.0, alpha=-1.0)
    W_q_rot = Q_s.float().view(Ec, N, K // bs, bs) * Sc.float().unsqueeze(-1)
    W_rec = ((W_q_rot.view(Ec, N, K // block_size, block_size) @ H_mat.T).view(Ec, N, K) * signs.unsqueeze(0)).to(W_bf.dtype)
    q = (Q_s.to(torch.int32) + 8).view(Ec, N, K // 8, 8)
    pu32 = (
        torch.sum(q[..., 0::2] << shf, dim=-1, dtype=torch.int32)
        | torch.sum(q[..., 1::2] << (shf + 4), dim=-1, dtype=torch.int32)
    ).to(torch.uint32).contiguous()
    return pu32.cpu().numpy(), Sc.contiguous().cpu().numpy(), W_rec

def verify_i4_pack_roundtrip(dev: str):
    shf = make_pack_shf(dev)
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    w = torch.randn((2, 32, 512), device=dev, dtype=torch.float32)
    dt, _, db_ref, sb_ref = quant_rht_i4(w, H512, H1024, dev)
    assert dt == 4
    pu_ref = torch.from_numpy(np.frombuffer(db_ref, dtype=np.uint32).copy().reshape(2, 32, 64)).to(dev).to(torch.int64)
    sh4 = torch.arange(0, 32, 4, device=dev, dtype=torch.int64)
    q_ref = (((pu_ref.unsqueeze(-1) >> sh4) & 0xF) - 8).reshape(64, 512).to(torch.int8)
    sc_ref = torch.from_numpy(np.frombuffer(sb_ref, dtype=np.float16).copy().reshape(64, 8)).to(dev)
    p_rt, s_rt = pack_i4(q_ref, sc_ref, shf)
    assert p_rt.tobytes() == db_ref, "INT4 pack roundtrip mismatch vs quant_rht_i4!"
    assert s_rt.tobytes() == sb_ref, "INT4 scale roundtrip mismatch vs quant_rht_i4!"
    U_id = torch.eye(512, device=dev).unsqueeze(0).expand(2, 512, 512)
    hd_id = torch.ones((2, 512), device=dev)
    pu, sc, w_rec = gptq_rht_i4_batched(w, U_id, hd_id, H512, 512, shf, rht_signs(512, dev))
    assert pu.tobytes().__len__() == len(db_ref) and sc.tobytes().__len__() == len(sb_ref)
    cos = F.cosine_similarity(w.reshape(-1), w_rec.reshape(-1), dim=0).item()
    assert cos > 0.99, f"Unexpected low GPTQ identity cos={cos}"

def build_calib_sequences(calib_path: Path, tok: Qwen4FastTokenizer, per_dom: int, max_len: int):
    rows = [json.loads(l) for l in calib_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_dom: dict[str, list[tuple[np.ndarray, int]]] = {"jp": [], "code": [], "math": []}
    dom_tok_counts = {"jp": 0, "code": 0, "math": 0}
    all_seqs = []
    for row in rows:
        d = row.get("domain", "jp")
        if d not in by_dom or len(by_dom[d]) >= per_dom: continue
        u = row.get("user", "").strip()
        a = row.get("assistant", "").strip()
        if not u or not a: continue
        thinking = bool(row.get("thinking", False))
        prm = f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")
        p_ids = tok.encode(prm)
        a_ids = tok.encode(a + "<|im_end|>")
        if len(p_ids) >= max_len - 16 or len(a_ids) < 16: continue
        ids = np.concatenate([p_ids, a_ids])[:max_len]
        ls = int(len(p_ids) - 1)
        if len(ids) - ls < 16: continue
        by_dom[d].append((ids, ls))
        all_seqs.append((d, ids, ls))
        dom_tok_counts[d] += len(ids)
    tok_weights = []
    for d, ids, _ in all_seqs:
        tok_weights.append(np.full(len(ids), 1.0 / math.sqrt(max(1, dom_tok_counts[d])), dtype=np.float32))
    w_tok = torch.from_numpy(np.concatenate(tok_weights))
    return by_dom, all_seqs, w_tok

def run_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    xf = x.float()
    if group_size is not None: xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None: out = out.flatten(-2)
    return (out * (1.0 + w.float())).type_as(x)

def run_gr(h: torch.Tensor, pfx: str, lt, hc: int, H: int, eps: float, use_combine: bool = True):
    hn = run_rmsnorm(h, lt(f"{pfx}.hc_norm.weight"), eps, group_size=H)
    wd = F.silu(F.linear(hn, lt(f"{pfx}.input_mix_weight_down.weight")) / hc)
    wu = torch.sigmoid(F.linear(wd, lt(f"{pfx}.input_mix_weight_up.weight"))).unflatten(-1, (hc, H))
    mixed = (wu * hn.unflatten(-1, (hc, H))).mean(dim=-2)
    if not use_combine: return mixed
    inj = 2.0 * torch.sigmoid(F.linear(hn, lt(f"{pfx}.block_inject_weight.weight")) / hc)
    return mixed, inj

def compute_ple_layer_cpu_ids(padded_ids: torch.Tensor, cfg: dict, ple_prefix: str, lt_cpu) -> tuple[torch.Tensor, int]:
    nsz = int(cfg.get("ngram_size", 3))
    clen = nsz - 1
    hpn = int(cfg.get("heads_per_ngram", 8))
    eos = cfg.get("eos_token_id", 248044)
    eos = int(eos[0] if isinstance(eos, list) else eos)
    mults = lt_cpu(f"{ple_prefix}.ple_embedding.layer_multipliers").long()
    vsizes = lt_cpu(f"{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes").long()
    offsets = lt_cpu(f"{ple_prefix}.ple_embedding.ngram_heads_offsets").long()
    bs, sl = padded_ids.shape
    prev = padded_ids.new_full((bs, clen), eos)
    hist = torch.cat([prev, padded_ids.long()], dim=-1)
    pos = torch.arange(sl + clen, dtype=torch.long)
    eos_pos = torch.where(hist == eos, pos, -1)
    prev_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    shifts = []
    for s in range(nsz):
        src_pos = pos - s
        shifted = hist.gather(1, src_pos.clamp_min(0).unsqueeze(0).expand(bs, -1))
        valid = (pos_in_seg >= s) & (src_pos.unsqueeze(0) >= 0)
        shifts.append(torch.where(valid, shifted, hist.new_full((), eos)))
    blocks = []
    for ng in range(2, nsz + 1):
        s0 = (ng - 2) * hpn
        s1 = s0 + hpn
        mixed = shifts[0] * mults[0]
        for p in range(1, ng): mixed = torch.bitwise_xor(mixed, shifts[p] * mults[p])
        hv = vsizes[s0:s1].view(1, 1, -1)
        ho = offsets[s0:s1].view(1, 1, -1)
        blocks.append(torch.remainder(mixed.unsqueeze(-1), hv) + ho)
    return torch.cat(blocks, dim=-1)[:, -sl:], eos

def gather_ple_rows(nids: torch.Tensor, ple_keys: list[str], nsf: dict) -> tuple[torch.Tensor, torch.Tensor]:
    def shard_idx(k: str) -> int:
        m = re.search(r"shard_(\d+)\.weight$", k)
        return int(m.group(1)) if m else 0
    ple_keys = sorted(ple_keys, key=shard_idx)
    uniq, inv = torch.unique(nids.reshape(-1), return_inverse=True)
    uniq_np = uniq.numpy()
    gathered = None
    row_base = 0
    import bisect
    for k in ple_keys:
        sf, ok = nsf[k]
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            slc = f.get_slice(ok)
            nr, hd = int(slc.get_shape()[0]), int(slc.get_shape()[1])
            lo = bisect.bisect_left(uniq_np, row_base)
            hi = bisect.bisect_left(uniq_np, row_base + nr)
            if hi > lo:
                t = f.get_tensor(ok)
                if gathered is None: gathered = torch.empty((len(uniq_np), hd), dtype=t.dtype)
                local_idx = torch.from_numpy(uniq_np[lo:hi] - row_base).long()
                gathered[lo:hi] = t[local_idx]
                del t
        row_base += nr
    assert gathered is not None
    return gathered, inv.view(nids.shape)

@torch.no_grad()
def gptq_linear_weight(
    W_bf: torch.Tensor,
    act_tokens: torch.Tensor,
    w_tok_gpu: torch.Tensor,
    H512: torch.Tensor,
    H1024: torch.Tensor,
    shf: torch.Tensor,
    damp: float = 0.01,
    row_chunk: int = 32768,
) -> tuple[tuple[int, list[int], bytes, bytes], torch.Tensor | None]:
    N, K = W_bf.shape
    dev = W_bf.device
    if (K % 512) == 0:
        dt_code = 4
        blk_sz = 1024 if (K % 1024) == 0 else 512
        H_mat = H1024 if blk_sz == 1024 else H512
        sig = rht_signs(K, dev)
    elif (K % 64) == 0:
        dt_code = 5
        blk_sz = K
        H_mat = torch.eye(K, device=dev, dtype=torch.float32)
        sig = torch.ones((1, K), device=dev, dtype=torch.float32)
    else: raise ValueError(f"gptq_linear_weight unsupported K={K}")
    x_w = act_tokens.float() * w_tok_gpu
    x_rot = ((x_w * sig).view(x_w.shape[0], K // blk_sz, blk_sz) @ H_mat).view(x_w.shape[0], K)
    H_cov = (x_rot.T @ x_rot).unsqueeze(0)
    damp_v = torch.tensor([damp], device=dev, dtype=torch.float32)
    U, hd = build_hessian_cholesky_batched(H_cov, damp_v)
    del x_w, x_rot, H_cov
    p_chunks, s_chunks, rec_chunks = [], [], []
    keep_rec = N <= 32768
    for r0 in range(0, N, row_chunk):
        r1 = min(N, r0 + row_chunk)
        p_c, s_c, w_rc = gptq_rht_i4_batched(W_bf[r0:r1].unsqueeze(0), U, hd, H_mat, blk_sz, shf, sig)
        p_chunks.append(p_c[0])
        s_chunks.append(s_c[0])
        if keep_rec: rec_chunks.append(w_rc[0])
    db = np.concatenate(p_chunks, axis=0).tobytes()
    sb = np.concatenate(s_chunks, axis=0).tobytes()
    w_rec = torch.cat(rec_chunks, dim=0) if keep_rec else None
    del U, hd
    return (dt_code, [N, K], db, sb), w_rec

@torch.no_grad()
def gptq_gr_pair(h: torch.Tensor, pfx: str, lt_gpu, valid_flat_gpu, w_tok_gpu, hc: int, H: int, eps: float, H512, H1024, shf, damp: float, out_dict: dict):
    hn = run_rmsnorm(h, lt_gpu(f"{pfx}.hc_norm.weight"), eps, group_size=H)
    hn_v = hn.view(-1, hc * H)[valid_flat_gpu]
    wd_w = lt_gpu(f"{pfx}.input_mix_weight_down.weight")
    wu_w = lt_gpu(f"{pfx}.input_mix_weight_up.weight")
    out_dict[f"{pfx}.input_mix_weight_down.weight"], wd_q = gptq_linear_weight(wd_w, hn_v, w_tok_gpu, H512, H1024, shf, damp)
    wd_act = (F.silu(F.linear(hn_v, wd_q).float() / hc)).bfloat16()
    out_dict[f"{pfx}.input_mix_weight_up.weight"], _ = gptq_linear_weight(wu_w, wd_act, w_tok_gpu, H512, H1024, shf, damp)
    del hn, hn_v, wd_w, wu_w, wd_q, wd_act

@torch.no_grad()
def run_bf16_teacher_and_gptq(
    model_dir: Path,
    all_seqs: list[tuple[str, np.ndarray, int]],
    w_tok: torch.Tensor,
    gptq_dir: Path,
    ref_out_path: Path,
    damp: float = 0.01,
    skip_gptq: bool = False,
    nonmoe_gptq: bool = False,
    gr_gptq: bool = False,
    lora: str | None = None,
    lora_scale: float = 1.0,
    repo: str = "",
    moe_bits: int = 4,
    keep_i4_layers: set[int] | None = None,
):
    dev = "cuda"
    rcfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {**rcfg, **rcfg.get("text_config", {})}
    H = int(cfg["hidden_size"])
    hc = int(cfg.get("hc_count", 4))
    nl = int(cfg["num_hidden_layers"])
    Hq = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    D = int(cfg["head_dim"])
    Hk = int(cfg["linear_num_key_heads"])
    Hv = int(cfg["linear_num_value_heads"])
    dk = int(cfg["linear_key_head_dim"])
    dv = int(cfg["linear_value_head_dim"])
    E = int(cfg["num_experts"])
    tk = int(cfg["num_experts_per_tok"])
    Im = int(cfg["moe_intermediate_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    eos = cfg.get("eos_token_id", 248044)
    eos = int(eos[0] if isinstance(eos, list) else eos)
    rp = cfg.get("rope_parameters", {}) or {}
    rot = int(round(D * float(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))))
    rtheta = float(rp.get("rope_theta", cfg.get("rope_theta", 1e7)))
    ltp = cfg.get("layer_types", [])
    fi = int(cfg.get("full_attention_interval", 4))
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    gdn_sig = (cfg.get("output_gate_type") or cfg.get("hidden_act", "sigmoid")) == "sigmoid"
    nsf: dict[str, tuple[Path, str]] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if any(s in k for s in ("visual.", "vision_tower", "mtp.")): continue
                nsf[_norm_key(k)] = (sf, k)
    def lt_gpu(nk: str) -> torch.Tensor:
        sf, ok = nsf[nk]
        with safe_open(str(sf), framework="pt", device=dev) as f:
            t = f.get_tensor(ok)
            return t.bfloat16() if t.is_floating_point() and t.dtype not in (torch.float32,) else t
    lt_gpu, lora_info = _attach_lora_merger(lt_gpu, lora, float(lora_scale), dev)
    def lt_cpu(nk: str) -> torch.Tensor:
        sf, ok = nsf[nk]
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            return f.get_tensor(ok)
    B = len(all_seqs)
    seq_lens = [len(s[1]) for s in all_seqs]
    S_max = max(seq_lens)
    pad_ids = torch.full((B, S_max), eos, dtype=torch.long)
    valid_mask = torch.zeros((B, S_max), dtype=torch.bool)
    for b, (_, ids, _) in enumerate(all_seqs):
        sl = len(ids)
        pad_ids[b, :sl] = torch.from_numpy(ids).long()
        valid_mask[b, :sl] = True
    valid_flat_cpu = valid_mask.view(-1)
    valid_flat_gpu = valid_flat_cpu.to(dev)
    assert int(valid_flat_cpu.sum().item()) == int(w_tok.numel())
    emb_w = lt_gpu("model.embed_tokens.weight")
    h_cpu = emb_w[pad_ids.to(dev)].repeat(1, 1, hc).cpu()
    del emb_w
    torch.cuda.empty_cache()
    inv = 1.0 / (rtheta ** (torch.arange(0, rot, 2, device=dev, dtype=torch.float32) / rot))
    pos = torch.arange(S_max, device=dev, dtype=torch.float32).unsqueeze(0)
    freqs = pos.unsqueeze(-1) * inv
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).bfloat16()
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).bfloat16()
    gptq_dir.mkdir(parents=True, exist_ok=True)
    writing_packs = (not skip_gptq) or nonmoe_gptq or gr_gptq
    meta_file = gptq_dir / "meta.json"
    has_packs = any(gptq_dir.glob("*.pt"))
    if meta_file.exists() and has_packs: _verify_gptq_meta(gptq_dir, lora_info, require_meta_on_base=True)
    elif has_packs and (lora_info is not None) and writing_packs:
        raise RuntimeError(f"Untagged GPTQ packs already exist in {gptq_dir}; use a fresh --gptq-dir when passing --lora.")
    if writing_packs:
        meta_payload = {
            "schema": "qwen4_gptq_meta_v1",
            "repo": repo,
            "model_dir": str(model_dir),
            "lora": lora_info["lora"] if lora_info else None,
            "lora_scale": float(lora_info["lora_scale"]) if lora_info else 1.0,
            "lora_fingerprint": lora_info["lora_fingerprint"] if lora_info else None,
            "n_lora": int(lora_info["n_lora"]) if lora_info else 0,
            "n_modules_to_save": int(lora_info["n_modules_to_save"]) if lora_info else 0,
            "damp": float(damp),
        }
        meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    sig512 = rht_signs(512, dev)
    sig2048 = rht_signs(2048, dev)
    shf = make_pack_shf(dev)
    w_tok_gpu = w_tok.to(dev).unsqueeze(1)
    ple_shard_pat = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding(?:\.shard_\d+)?\.weight$")
    ple_groups: dict[int, list[str]] = {}
    for nk in nsf:
        m = ple_shard_pat.match(nk)
        if m: ple_groups.setdefault(int(m.group(1)), []).append(nk)
    layer_stats = []
    t0 = time.time()
    print(f"[TEACHER+GPTQ] Streaming {nl} BF16 layers on GPU (B={B}, S_max={S_max}, valid_tok={int(w_tok.numel())})...")
    for l in range(nl):
        px = f"model.layers.{l}"
        h = h_cpu.to(dev, non_blocking=True)
        if l in ple_groups:
            nids, _ = compute_ple_layer_cpu_ids(pad_ids, cfg, f"{px}.ple", lt_cpu)
            ple_tbl_cpu, ple_inv = gather_ple_rows(nids, ple_groups[l], nsf)
            ple_emb = ple_tbl_cpu.to(dev).bfloat16()[ple_inv.to(dev)].flatten(-2)
            del ple_tbl_cpu, ple_inv
            kp = lt_gpu(f"{px}.ple.key_proj.weight")
            vp = lt_gpu(f"{px}.ple.value_proj.weight")
            nk_w = lt_gpu(f"{px}.ple.norm_key.weight")
            nq_w = lt_gpu(f"{px}.ple.norm_query.weight")
            nc_w = lt_gpu(f"{px}.ple.norm_conv.weight")
            cw = lt_gpu(f"{px}.ple.conv1d.weight")
            if cw.ndim == 2: cw = cw.unsqueeze(1)
            kn = run_rmsnorm(F.linear(ple_emb, kp), nk_w, eps, H).unflatten(-1, (hc, H))
            val = F.linear(ple_emb, vp)
            qn = run_rmsnorm(h, nq_w, eps, H).unflatten(-1, (hc, H))
            gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(H)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
            gvn = run_rmsnorm(gv, nc_w, eps, H)
            dil = int(cfg.get("ngram_size", 3))
            pad_c = (cw.shape[-1] - 1) * dil
            cv = F.silu(F.conv1d(F.pad(gvn.transpose(1, 2), (pad_c, 0)), cw, groups=hc * H, dilation=dil)).transpose(1, 2)
            h = h + gv + cv
            del ple_emb, kp, vp, nk_w, nq_w, nc_w, cw, kn, val, qn, gate, gv, gvn, cv
        xm, inj_a = run_gr(h, f"{px}.attn_hyper_connection", lt_gpu, hc, H, eps, True)
        gr_file = gptq_dir / f"gr_l{l:02d}.pt"
        need_gr = gr_gptq and (not gr_file.exists())
        gr_pack: dict = {}
        if need_gr:
            gptq_gr_pair(h, f"{px}.attn_hyper_connection", lt_gpu, valid_flat_gpu, w_tok_gpu, hc, H, eps, H512, H1024, shf, damp, gr_pack)
        nm_file = gptq_dir / f"nonmoe_l{l:02d}.pt"
        need_nm = nonmoe_gptq and (not nm_file.exists())
        nm_pack: dict = {}
        xm_a_v = xm.view(-1, H)[valid_flat_gpu] if (need_nm or need_gr) else None
        is_full = (ltp[l] == "full_attention") if l < len(ltp) else ((l + 1) % fi == 0)
        if is_full:
            n_idx_h = int(cfg.get("indexer_n_heads", 4))
            d_idx = int(cfg.get("indexer_head_dim", 128))
            comp_r = int(cfg.get("indexer_compress_ratio", 4))
            bud = int(cfg.get("indexer_budget", 2048))
            gb = bud // comp_r
            qkv_w = torch.cat([lt_gpu(f"{px}.self_attn.q_proj.weight"), lt_gpu(f"{px}.self_attn.k_proj.weight"), lt_gpu(f"{px}.self_attn.v_proj.weight")], dim=0)
            if lora_info is not None: qkv_w = lora_info["merge_tensor"](f"{px}.self_attn.qkv_proj.weight", qkv_w)
            qkv = F.linear(xm, qkv_w)
            if need_nm:
                nm_pack[f"{px}.self_attn.qkv_proj.weight"], _ = gptq_linear_weight(qkv_w, xm_a_v, w_tok_gpu, H512, H1024, shf, damp)
            del qkv_w
            q_raw_g, k_raw, v_raw = torch.split(qkv, [Hq * D * 2, Hkv * D, Hkv * D], dim=-1)
            q_raw, gate = torch.chunk(q_raw_g.view(B, S_max, Hq, D * 2), 2, dim=-1)
            q = apply_rope_partial(run_rmsnorm(q_raw, lt_gpu(f"{px}.self_attn.q_norm.weight"), eps).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
            k = apply_rope_partial(run_rmsnorm(k_raw.view(B, S_max, Hkv, D), lt_gpu(f"{px}.self_attn.k_norm.weight"), eps).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
            v = v_raw.view(B, S_max, Hkv, D).transpose(1, 2)
            iqk_w = lt_gpu(f"{px}.self_attn.indexer.index_qk_proj.weight")
            iqk = F.linear(xm, iqk_w)
            if need_gr:
                gr_pack[f"{px}.self_attn.indexer.index_qk_proj.weight"], _ = gptq_linear_weight(iqk_w, xm_a_v, w_tok_gpu, H512, H1024, shf, damp)
            del iqk_w
            iq, ik = torch.split(iqk, [n_idx_h * d_idx, d_idx], dim=-1)
            iq = apply_rope_partial(run_rmsnorm(iq.view(B, S_max, n_idx_h, d_idx), lt_gpu(f"{px}.self_attn.indexer.q_layernorm.weight"), eps), cos.unsqueeze(2), sin.unsqueeze(2))
            ikn_w = lt_gpu(f"{px}.self_attn.indexer.k_layernorm.weight")
            rep = Hq // Hkv
            k_rep = k.repeat_interleave(rep, dim=1)
            v_rep = v.repeat_interleave(rep, dim=1)
            cg = S_max // comp_r
            scores = None
            if cg > 0:
                ik_g = run_rmsnorm(ik[:, : cg * comp_r].view(B, cg, comp_r, d_idx).float().mean(dim=2).bfloat16(), ikn_w, eps)
                ik_g = apply_rope_partial(ik_g, cos[:, : cg * comp_r : comp_r], sin[:, : cg * comp_r : comp_r])
                scores = torch.einsum("bthd,bgd->bthg", iq.float(), ik_g.float()).relu().sum(dim=2) / math.sqrt(d_idx)
            mask = torch.zeros(B, S_max, S_max, dtype=torch.bool, device=dev)
            if cg <= gb:
                causal = torch.tril(torch.ones(S_max, S_max, dtype=torch.bool, device=dev))
                mask[:] = causal.unsqueeze(0)
            else:
                for t in range(S_max):
                    t_cg = (t + 1) // comp_r
                    tail0 = t_cg * comp_r
                    if t_cg <= gb: mask[:, t, : t + 1] = True
                    else:
                        _, top_g = torch.topk(scores[:, t, :t_cg], gb, dim=-1)
                        exp_idx = (top_g.unsqueeze(-1) * comp_r + torch.arange(comp_r, device=dev)).view(B, -1)
                        mask[:, t].scatter_(1, exp_idx, True)
                        mask[:, t, tail0 : t + 1] = True
            attn = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * (D ** -0.5)
            attn = attn.masked_fill(~mask.unsqueeze(1), float("-inf"))
            attn_out = torch.matmul(torch.softmax(attn, dim=-1), v_rep.float()).transpose(1, 2).contiguous().view(B, S_max, Hq * D).bfloat16()
            attn_out = attn_out * torch.sigmoid(gate.reshape(B, S_max, Hq * D))
            o_w = lt_gpu(f"{px}.self_attn.o_proj.weight")
            y_attn = F.linear(attn_out, o_w)
            if need_nm:
                nm_pack[f"{px}.self_attn.o_proj.weight"], _ = gptq_linear_weight(o_w, attn_out.view(-1, Hq * D)[valid_flat_gpu], w_tok_gpu, H512, H1024, shf, damp)
            del qkv, q, k, v, k_rep, v_rep, iqk, iq, ik, mask, attn, attn_out, o_w
        else:
            qkvz_w = torch.cat([lt_gpu(f"{px}.linear_attn.in_proj_qkv.weight"), lt_gpu(f"{px}.linear_attn.in_proj_z.weight")], dim=0)
            ab_w = torch.cat([lt_gpu(f"{px}.linear_attn.in_proj_a.weight"), lt_gpu(f"{px}.linear_attn.in_proj_b.weight")], dim=0)
            if lora_info is not None:
                qkvz_w = lora_info["merge_tensor"](f"{px}.linear_attn.in_proj_qkvz.weight", qkvz_w)
                ab_w = lora_info["merge_tensor"](f"{px}.linear_attn.in_proj_ab.weight", ab_w)
            qkvz = F.linear(xm, qkvz_w)
            ab = F.linear(xm, ab_w).float()
            if need_nm:
                nm_pack[f"{px}.linear_attn.in_proj_qkvz.weight"], _ = gptq_linear_weight(qkvz_w, xm_a_v, w_tok_gpu, H512, H1024, shf, damp)
            del qkvz_w, ab_w
            cdim = 2 * Hk * dk + Hv * dv
            qkv_raw, z_raw = torch.split(qkvz, [cdim, Hv * dv], dim=-1)
            cw = lt_gpu(f"{px}.linear_attn.conv1d.weight")
            if cw.ndim == 2: cw = cw.unsqueeze(1)
            qkv_c = F.silu(F.conv1d(F.pad(qkv_raw.transpose(1, 2), (3, 0)), cw, groups=cdim)).transpose(1, 2)
            q, k, v = torch.split(qkv_c, [Hk * dk, Hk * dk, Hv * dv], dim=-1)
            q = q.view(B, S_max, Hk, dk).float().repeat_interleave(Hv // Hk, dim=2)
            k = k.view(B, S_max, Hk, dk).float().repeat_interleave(Hv // Hk, dim=2)
            v = v.view(B, S_max, Hv, dv).float()
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (dk ** -0.5)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            a, b = ab[:, :, :Hv], ab[:, :, Hv:]
            beta = torch.sigmoid(b)
            g = -lt_gpu(f"{px}.linear_attn.A_log").float().exp() * F.softplus(a + lt_gpu(f"{px}.linear_attn.dt_bias").float())
            state = torch.zeros(B, Hv, dk, dv, device=dev, dtype=torch.float32)
            outs = []
            for t in range(S_max):
                state = state * g[:, t].exp().view(B, Hv, 1, 1)
                kt, vt, qt = k[:, t], v[:, t], q[:, t]
                pred = (state * kt.unsqueeze(-1)).sum(dim=-2)
                dl = (vt - pred) * beta[:, t].unsqueeze(-1)
                state = state + kt.unsqueeze(-1) * dl.unsqueeze(-2)
                outs.append((state * qt.unsqueeze(-1)).sum(dim=-2))
            core = torch.stack(outs, dim=1)
            nw_g = lt_gpu(f"{px}.linear_attn.norm.weight").float()
            cf = core.reshape(-1, dv)
            cf = nw_g * cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + eps)
            zf = z_raw.reshape(-1, dv).float()
            cf = cf * (torch.sigmoid(zf) if gdn_sig else F.silu(zf))
            cf_bf = cf.view(B, S_max, Hv * dv).bfloat16()
            dn_o_w = lt_gpu(f"{px}.linear_attn.out_proj.weight")
            y_attn = F.linear(cf_bf, dn_o_w)
            if need_nm:
                nm_pack[f"{px}.linear_attn.out_proj.weight"], _ = gptq_linear_weight(dn_o_w, cf_bf.view(-1, Hv * dv)[valid_flat_gpu], w_tok_gpu, H512, H1024, shf, damp)
            del qkvz, ab, qkv_c, q, k, v, state, outs, core, cf, zf, cf_bf, dn_o_w
        if xm_a_v is not None: del xm_a_v
        h = h + (y_attn.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
        del xm, inj_a, y_attn
        xm_m, inj_m = run_gr(h, f"{px}.mlp_hyper_connection", lt_gpu, hc, H, eps, True)
        if need_gr:
            gptq_gr_pair(h, f"{px}.mlp_hyper_connection", lt_gpu, valid_flat_gpu, w_tok_gpu, hc, H, eps, H512, H1024, shf, damp, gr_pack)
            torch.save(gr_pack, gr_file)
            print(f"  [GR-GPTQ L{l:02d}/{nl}] saved ({time.time()-t0:.1f}s)")
        del gr_pack
        xm_v = xm_m.view(-1, H)[valid_flat_gpu]
        shg_w = lt_gpu(f"{px}.mlp.shared_expert.gate_proj.weight")
        shu_w = lt_gpu(f"{px}.mlp.shared_expert.up_proj.weight")
        shd_w = lt_gpu(f"{px}.mlp.shared_expert.down_proj.weight")
        sh_g = F.linear(xm_v, shg_w)
        sh_u = F.linear(xm_v, shu_w)
        sh_out_v = F.linear(F.silu(sh_g) * sh_u, shd_w)
        sh_out_v = torch.sigmoid(F.linear(xm_v, lt_gpu(f"{px}.mlp.shared_expert_gate.weight"))) * sh_out_v
        if need_nm:
            nm_pack[f"{px}.mlp.shared_expert.gate_proj.weight"], shg_q = gptq_linear_weight(shg_w, xm_v, w_tok_gpu, H512, H1024, shf, damp)
            nm_pack[f"{px}.mlp.shared_expert.up_proj.weight"], shu_q = gptq_linear_weight(shu_w, xm_v, w_tok_gpu, H512, H1024, shf, damp)
            sh_act_q = (F.silu(F.linear(xm_v, shg_q).float()) * F.linear(xm_v, shu_q).float()).bfloat16()
            nm_pack[f"{px}.mlp.shared_expert.down_proj.weight"], _ = gptq_linear_weight(shd_w, sh_act_q, w_tok_gpu, H512, H1024, shf, damp)
            torch.save(nm_pack, nm_file)
            print(f"  [NONMOE-GPTQ L{l:02d}/{nl}] saved ({time.time()-t0:.1f}s)")
            del shg_q, shu_q, sh_act_q
        del sh_g, sh_u, shg_w, shu_w, shd_w, nm_pack
        router_l = F.linear(xm_v, lt_gpu(f"{px}.mlp.gate.weight")).float()
        top_w, top_i = torch.topk(F.softmax(router_l, dim=-1), tk, dim=-1)
        if norm_topk: top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        del router_l
        W_gu_all = lt_gpu(f"{px}.mlp.experts.gate_up_proj")
        W_dn_all = lt_gpu(f"{px}.mlp.experts.down_proj")
        lp_file = gptq_dir / f"layer_{l:02d}.pt"
        need_gptq = (not skip_gptq) and (not lp_file.exists())
        flat_e = top_i.reshape(-1)
        flat_tok = torch.arange(xm_v.shape[0], device=dev).unsqueeze(1).expand(-1, tk).reshape(-1)
        flat_w = top_w.reshape(-1)
        perm = torch.argsort(flat_e, stable=True)
        e_sorted = flat_e[perm]
        tok_sorted = flat_tok[perm]
        w_sorted = flat_w[perm]
        counts = torch.bincount(e_sorted, minlength=E)
        offs = torch.zeros(E + 1, device=dev, dtype=torch.long)
        offs[1:] = torch.cumsum(counts, dim=0)
        offs_cpu = offs.cpu().tolist()
        cnts_cpu = counts.cpu().tolist()
        y_moe_bf = torch.zeros_like(xm_v)
        for e in range(E):
            n_e = cnts_cpu[e]
            if n_e == 0: continue
            s, t = offs_cpu[e], offs_cpu[e + 1]
            p_e = tok_sorted[s:t]
            w_e = w_sorted[s:t].unsqueeze(1)
            gu = F.linear(xm_v[p_e], W_gu_all[e])
            g_b, u_b = gu.chunk(2, dim=-1)
            yb = F.linear((F.silu(g_b.float()) * u_b.float()).bfloat16(), W_dn_all[e])
            y_moe_bf.index_add_(0, p_e, (w_e * yb.float()).bfloat16())
        if need_gptq:
            use_i3 = (moe_bits == 3) and (l not in (keep_i4_layers or set()))
            q_fn = gptq_rht_i3_batched if use_i3 else gptq_rht_i4_batched
            q_dt = 8 if use_i3 else 4
            y_moe_rtn = torch.zeros_like(xm_v)
            y_moe_gptq = torch.zeros_like(xm_v)
            gu_p_chunks, gu_s_chunks = [], []
            dn_p_chunks, dn_s_chunks = [], []
            chunk_e = 64 if E >= 64 else E
            for e0 in range(0, E, chunk_e):
                e1 = min(E, e0 + chunk_e)
                Ec = e1 - e0
                U_id_gu = torch.eye(H, device=dev).unsqueeze(0).expand(Ec, H, H)
                hd_id_gu = torch.ones((Ec, H), device=dev)
                _, _, W_gu_rtn = q_fn(W_gu_all[e0:e1], U_id_gu, hd_id_gu, H1024, 1024, shf, sig2048)
                U_id_dn = torch.eye(Im, device=dev).unsqueeze(0).expand(Ec, Im, Im)
                hd_id_dn = torch.ones((Ec, Im), device=dev)
                _, _, W_dn_rtn = q_fn(W_dn_all[e0:e1], U_id_dn, hd_id_dn, H512, 512, shf, sig512[:, :Im])
                H_gu = torch.zeros((Ec, H, H), device=dev, dtype=torch.float32)
                damp_v = torch.full((Ec,), damp, device=dev, dtype=torch.float32)
                for ii, e in enumerate(range(e0, e1)):
                    n_e = cnts_cpu[e]
                    if n_e == 0: continue
                    s, t = offs_cpu[e], offs_cpu[e + 1]
                    p_e = tok_sorted[s:t]
                    w_e = w_sorted[s:t].unsqueeze(1)
                    xe = xm_v[p_e]
                    gr, ur = F.linear(xe, W_gu_rtn[ii]).chunk(2, dim=-1)
                    yr = F.linear((F.silu(gr.float()) * ur.float()).bfloat16(), W_dn_rtn[ii])
                    y_moe_rtn.index_add_(0, p_e, (w_e * yr.float()).bfloat16())
                    if n_e >= 16:
                        if n_e < 256: damp_v[ii] = max(damp, 0.05 * (256.0 / n_e))
                        xe_w = xe.float() * w_tok_gpu[p_e]
                        xe_rot = ((xe_w * sig2048).view(n_e, H // 1024, 1024) @ H1024).view(n_e, H)
                        H_gu[ii] = xe_rot.T @ xe_rot
                del W_gu_rtn, W_dn_rtn
                U_gu, hd_gu = build_hessian_cholesky_batched(H_gu, damp_v)
                del H_gu
                p_gu, s_gu, W_gu_q = q_fn(W_gu_all[e0:e1], U_gu, hd_gu, H1024, 1024, shf, sig2048)
                gu_p_chunks.append(p_gu); gu_s_chunks.append(s_gu)
                del U_gu, hd_gu
                H_dn = torch.zeros((Ec, Im, Im), device=dev, dtype=torch.float32)
                xdn_cache = {}
                for ii, e in enumerate(range(e0, e1)):
                    n_e = cnts_cpu[e]
                    if n_e == 0: continue
                    s, t = offs_cpu[e], offs_cpu[e + 1]
                    p_e = tok_sorted[s:t]
                    gq, uq = F.linear(xm_v[p_e], W_gu_q[ii]).chunk(2, dim=-1)
                    xdn_q = F.silu(gq.float()) * uq.float()
                    xdn_cache[e] = xdn_q
                    if n_e >= 16:
                        xdn_w = xdn_q * w_tok_gpu[p_e]
                        xdn_rot = ((xdn_w * sig512[:, :Im]).view(n_e, Im // 512, 512) @ H512).view(n_e, Im)
                        H_dn[ii] = xdn_rot.T @ xdn_rot
                del W_gu_q
                U_dn, hd_dn = build_hessian_cholesky_batched(H_dn, damp_v)
                del H_dn
                p_dn, s_dn, W_dn_q = q_fn(W_dn_all[e0:e1], U_dn, hd_dn, H512, 512, shf, sig512[:, :Im])
                dn_p_chunks.append(p_dn); dn_s_chunks.append(s_dn)
                del U_dn, hd_dn
                for ii, e in enumerate(range(e0, e1)):
                    if e not in xdn_cache: continue
                    s, t = offs_cpu[e], offs_cpu[e + 1]
                    p_e = tok_sorted[s:t]
                    w_e = w_sorted[s:t].unsqueeze(1)
                    yg = F.linear(xdn_cache[e].bfloat16(), W_dn_q[ii])
                    y_moe_gptq.index_add_(0, p_e, (w_e * yg.float()).bfloat16())
                del xdn_cache, W_dn_q
            db_gu = np.concatenate(gu_p_chunks, axis=0).tobytes()
            sb_gu = np.concatenate(gu_s_chunks, axis=0).tobytes()
            db_dn = np.concatenate(dn_p_chunks, axis=0).tobytes()
            sb_dn = np.concatenate(dn_s_chunks, axis=0).tobytes()
            torch.save(
                {
                    f"{px}.mlp.experts.gate_up_proj": (q_dt, [E, 2 * Im, H], db_gu, sb_gu),
                    f"{px}.mlp.experts.down_proj": (q_dt, [E, H, Im], db_dn, sb_dn),
                },
                lp_file,
            )
            norm_bf = torch.linalg.vector_norm(y_moe_bf.float() * w_tok_gpu).clamp(min=1e-6).item()
            err_rtn = torch.linalg.vector_norm((y_moe_bf.float() - y_moe_rtn.float()) * w_tok_gpu).item() / norm_bf
            err_gptq = torch.linalg.vector_norm((y_moe_bf.float() - y_moe_gptq.float()) * w_tok_gpu).item() / norm_bf
            layer_stats.append({"layer": l, "bits": 3 if use_i3 else 4, "rel_err_rtn": err_rtn, "rel_err_gptq": err_gptq})
            print(f"  [L{l:02d}/{nl} {'I3' if use_i3 else 'I4'}] RTN err={err_rtn*100:.2f}% -> GPTQ err={err_gptq*100:.2f}% ({time.time()-t0:.1f}s)")
            del y_moe_rtn, y_moe_gptq
        else:
            if (l + 1) % 8 == 0 or l == 0: print(f"  [TEACHER L{l:02d}/{nl}] forwarded BF16 ({time.time()-t0:.1f}s)")
        y_full_v = (y_moe_bf + sh_out_v)
        y_m_pad = torch.zeros((B * S_max, H), device=dev, dtype=torch.bfloat16)
        y_m_pad[valid_flat_cpu.to(dev)] = y_full_v
        y_m_pad = y_m_pad.view(B, S_max, H)
        h = h + (y_m_pad.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
        h_cpu = h.cpu()
        del h, xm_m, inj_m, xm_v, W_gu_all, W_dn_all, y_moe_bf, y_m_pad, y_full_v
        torch.cuda.empty_cache()
    h = h_cpu.to(dev)
    gr_mix_file = gptq_dir / "gr_mixer.pt"
    if gr_gptq and (not gr_mix_file.exists()):
        gr_mix_pack: dict = {}
        gptq_gr_pair(h, "model.hyper_connection_mixer", lt_gpu, valid_flat_gpu, w_tok_gpu, hc, H, eps, H512, H1024, shf, damp, gr_mix_pack)
        torch.save(gr_mix_pack, gr_mix_file)
        print(f"  [GR-GPTQ MIXER] saved ({time.time()-t0:.1f}s)")
    xm_fin = run_gr(h, "model.hyper_connection_mixer", lt_gpu, hc, H, eps, False)
    lm_w = lt_gpu("lm_head.weight") if "lm_head.weight" in nsf else lt_gpu("model.embed_tokens.weight")
    lm_nm_file = gptq_dir / "nonmoe_lm_head.pt"
    if nonmoe_gptq and (not lm_nm_file.exists()):
        lm_pack, _ = gptq_linear_weight(lm_w, xm_fin.view(-1, H)[valid_flat_gpu], w_tok_gpu, H512, H1024, shf, damp)
        torch.save({"lm_head.weight": lm_pack}, lm_nm_file)
        print(f"  [NONMOE-GPTQ lm_head] saved -> {lm_nm_file} ({time.time()-t0:.1f}s)")
    by_dom_seqs: dict[str, list[tuple[np.ndarray, int]]] = {"jp": [], "code": [], "math": []}
    by_dom_ref: dict[str, dict] = {}
    for d in ("jp", "code", "math"): by_dom_ref[d] = {"top_ids": [], "top_vals": [], "nll_sum": 0.0, "nll_cnt": 0}
    for b, (dom, ids, ls) in enumerate(all_seqs):
        sl = len(ids)
        xb = xm_fin[b, ls:sl]
        lg = F.linear(xb, lm_w).float()
        tv, ti = torch.topk(lg, 16, dim=-1)
        by_dom_seqs[dom].append((ids, ls))
        by_dom_ref[dom]["top_ids"].append(ti.cpu().numpy().astype(np.int32))
        by_dom_ref[dom]["top_vals"].append(tv.cpu().numpy().astype(np.float32))
        if sl - ls >= 2:
            tgts = torch.from_numpy(ids[ls + 1 : sl]).to(dev, torch.long)
            nll = F.cross_entropy(lg[:-1], tgts, reduction="sum").item()
            by_dom_ref[dom]["nll_sum"] += float(nll)
            by_dom_ref[dom]["nll_cnt"] += int(tgts.numel())
    for d in ("jp", "code", "math"):
        if by_dom_ref[d]["top_ids"]:
            by_dom_ref[d]["top_ids"] = np.concatenate(by_dom_ref[d]["top_ids"], axis=0)
            by_dom_ref[d]["top_vals"] = np.concatenate(by_dom_ref[d]["top_vals"], axis=0)
        else:
            by_dom_ref[d]["top_ids"] = np.zeros((0, 16), dtype=np.int32)
            by_dom_ref[d]["top_vals"] = np.zeros((0, 16), dtype=np.float32)
    ref_payload = {
        "by_dom_seqs": by_dom_seqs,
        "by_dom_ref": by_dom_ref,
        "layer_stats": layer_stats,
        "lora": lora_info["lora"] if lora_info else None,
        "lora_scale": float(lora_info["lora_scale"]) if lora_info else 1.0,
        "lora_fingerprint": lora_info["lora_fingerprint"] if lora_info else None,
    }
    ref_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ref_payload, ref_out_path)
    print(f"[TEACHER SAVED] {ref_out_path} ({time.time()-t0:.1f}s)")
    return ref_payload

def eval_ama_3dom(ama_path: Path, ref_payload: dict, kv_bits: int = 16, ple_path: Path | None = None) -> dict:
    by_dom_seqs = ref_payload["by_dom_seqs"]
    by_dom_ref = ref_payload["by_dom_ref"]
    dll = Qwen4EvalDLL(ama_path, ple_path=ple_path, kv_bits=kv_bits, max_ctx_cap=2048)
    per = {}
    try:
        info = dll.info()
        for d, seqs in by_dom_seqs.items():
            if not seqs: continue
            mi_l, mv_l = [], []
            nll_sum, nll_cnt = 0.0, 0
            for ids, ls in seqs:
                dll.reset()
                ti, tv, ns, nc = dll.prefill_top16_nll(ids, ls)
                mi_l.append(ti)
                mv_l.append(tv)
                nll_sum += ns
                nll_cnt += nc
            mi = np.concatenate(mi_l, axis=0)
            mv = np.concatenate(mv_l, axis=0)
            bi, bv = by_dom_ref[d]["top_ids"], by_dom_ref[d]["top_vals"]
            t1, t4, kl = compute_metrics(bi, bv, mi, mv)
            ppl_ref = math.exp(by_dom_ref[d]["nll_sum"] / max(1, by_dom_ref[d]["nll_cnt"]))
            ppl_ama = math.exp(nll_sum / max(1, nll_cnt))
            ppl_ratio = ppl_ama / max(1e-9, ppl_ref)
            nll_ratio = (nll_sum / max(1, nll_cnt)) / max(1e-9, (by_dom_ref[d]["nll_sum"] / max(1, by_dom_ref[d]["nll_cnt"])))
            per[d] = {"top1": t1, "top4": t4, "kl": kl, "ppl_ref": ppl_ref, "ppl_ama": ppl_ama, "ppl_ratio": ppl_ratio, "nll_ratio": nll_ratio}
    finally:
        dll.close()
    min_top1 = min(v["top1"] for v in per.values())
    max_kl = max(v["kl"] for v in per.values())
    max_ppl_ratio = max(v["ppl_ratio"] for v in per.values())
    max_nll_ratio = max(v["nll_ratio"] for v in per.values())
    return {
        "ama": str(ama_path),
        "vram_gb": info[9] / 1024.0,
        "min_top1": min_top1,
        "max_kl": max_kl,
        "max_ppl_ratio": max_ppl_ratio,
        "max_nll_ratio": max_nll_ratio,
        "domains": per,
    }

def main():
    p = argparse.ArgumentParser(description="Qwen4-35B-A3B BF16 Teacher, Block-GPTQ, and 99% Stop-Gate")
    p.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--calib", default=str(USERDATA_DIR / "calib_3dom_hv2.jsonl"))
    p.add_argument("--gptq-dir", default=str(USERDATA_DIR / "qwen4_gptq_packs"))
    p.add_argument("--ref-path", default=str(USERDATA_DIR / "qwen4_teacher_ref_3dom.pt"))
    p.add_argument("--out", default=None)
    p.add_argument("--ple-dtype", choices=("fp16", "bf16", "fp8"), default="fp16")
    p.add_argument("--per-dom", type=int, default=8)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--skip-gptq", action="store_true")
    p.add_argument("--nonmoe-gptq", action="store_true")
    p.add_argument("--gr-gptq", action="store_true")
    p.add_argument("--nonmoe-int4", choices=("none", "gdn_sh", "gdn_lm", "gdn_qsa_lm", "gdn_sh_lm", "all", "all_gr"), default="none")
    p.add_argument("--skip-ple", action="store_true")
    p.add_argument("--skip-convert", action="store_true")
    p.add_argument("--eval-only", default=None)
    p.add_argument("--ple-path", default=None)
    p.add_argument("--min-top1-gate", type=float, default=99.0)
    p.add_argument("--max-ppl-ratio", type=float, default=1.01)
    p.add_argument("--max-fp8-layers", type=int, default=6)
    p.add_argument("--lora", default=None)
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--moe-bits", type=int, choices=(4, 3), default=4)
    p.add_argument("--keep-i4-layers", default="")
    args = p.parse_args()
    if args.eval_only:
        ref_payload = torch.load(args.ref_path, map_location="cpu", weights_only=False)
        res = eval_ama_3dom(Path(args.eval_only), ref_payload, ple_path=Path(args.ple_path) if args.ple_path else None)
        print(json.dumps(res, indent=2))
        return
    dev = "cuda"
    verify_i4_pack_roundtrip(dev)
    print("[SELF-CHECK] INT4 pack roundtrip vs qwen4_portable.quant_rht_i4 PASS")
    if args.model_dir: md = Path(args.model_dir)
    else:
        from huggingface_hub import snapshot_download
        md = Path(snapshot_download(repo_id=args.repo, cache_dir=str(HF_CACHE_DIR / "hub"), local_files_only=True))
    tok = Qwen4FastTokenizer(md)
    by_dom, all_seqs, w_tok = build_calib_sequences(Path(args.calib), tok, args.per_dom, args.max_len)
    dom_info = " ".join(f"{d}={len(v)}({sum(len(x[0])-x[1] for x in v)}t)" for d, v in by_dom.items())
    print(f"[CALIB-3DOM] {dom_info} total_valid={int(w_tok.numel())} tokens")
    gptq_dir = Path(args.gptq_dir)
    ref_path = Path(args.ref_path)
    lora_spec = _norm_lora_spec(args.lora)
    if ref_path.exists() and args.skip_gptq and not args.nonmoe_gptq and not args.gr_gptq:
        ref_payload = torch.load(ref_path, map_location="cpu", weights_only=False)
        ref_lora = _norm_lora_spec(ref_payload.get("lora"))
        ref_sc = float(ref_payload.get("lora_scale", 1.0)) if ref_lora else 1.0
        arg_sc = float(args.lora_scale) if lora_spec else 1.0
        if ref_lora != lora_spec or abs(ref_sc - arg_sc) > 1e-6:
            sys.exit(f"[REF MISMATCH] ref_path lora={ref_lora!r} (scale={ref_sc}) != --lora={lora_spec!r} (scale={arg_sc})")
    else:
        keep_i4 = set(int(x) for x in str(args.keep_i4_layers or "").split(",") if x.strip())
        ref_payload = run_bf16_teacher_and_gptq(
            md,
            all_seqs,
            w_tok,
            gptq_dir,
            ref_path,
            damp=args.damp,
            skip_gptq=args.skip_gptq,
            nonmoe_gptq=args.nonmoe_gptq,
            gr_gptq=args.gr_gptq,
            lora=lora_spec,
            lora_scale=args.lora_scale,
            repo=args.repo,
            moe_bits=args.moe_bits,
            keep_i4_layers=keep_i4,
        )
    if args.skip_convert: return
    lora_suf = "-lora" if lora_spec is not None else ""
    out_ama = Path(args.out) if args.out else (MODELS_DIR / f"{args.repo.split('/')[-1].lower()}-int4-gptq{lora_suf}.ama")
    ranked_layers = [x["layer"] for x in sorted(ref_payload.get("layer_stats", []), key=lambda r: r["rel_err_gptq"], reverse=True)]
    fp8_layers: list[int] = []
    report_path = out_ama.with_suffix(".stopgate.json")
    for attempt in range(args.max_fp8_layers + 1):
        cmd = [
            sys.executable,
            "-B",
            str(QWEN4_DIR / "qwen4_portable.py"),
            "convert",
            "--model-dir",
            str(md),
            "--out",
            str(out_ama),
            "--profile",
            "int4-safe",
            "--ple-dtype",
            args.ple_dtype,
            "--gptq-dir",
            str(gptq_dir),
            "--fp8-layers",
            ",".join(str(x) for x in fp8_layers),
            "--nonmoe-int4",
            args.nonmoe_int4,
        ]
        if lora_spec is not None: cmd.extend(["--lora", str(lora_spec), "--lora-scale", str(args.lora_scale)])
        if args.skip_ple or (out_ama.with_suffix(".amaple").exists() and attempt > 0): cmd.append("--skip-ple")
        subprocess.run(cmd, check=True)
        eval_cmd = [sys.executable, "-B", str(QWEN4_DIR / "qwen4_gptq.py"), "--eval-only", str(out_ama), "--ref-path", str(ref_path)]
        if args.ple_path: eval_cmd.extend(["--ple-path", str(args.ple_path)])
        ev_raw = subprocess.check_output(eval_cmd, text=True)
        res = json.JSONDecoder().raw_decode(ev_raw[ev_raw.index("{") :])[0]
        res["fp8_layers"] = list(fp8_layers)
        dmsg = " ".join(f"{d}:top1={v['top1']:.2f}%,kl={v['kl']:.5f},ppl={v['ppl_ratio']:.4f}x" for d, v in res["domains"].items())
        print(
            f"[STOP-GATE try={attempt} fp8={fp8_layers}] "
            f"min_top1={res['min_top1']:.2f}% max_kl={res['max_kl']:.5f} max_ppl_ratio={res['max_ppl_ratio']:.4f}x | {dmsg}"
        )
        passed = (res["min_top1"] >= args.min_top1_gate) and (res["max_ppl_ratio"] <= args.max_ppl_ratio)
        res["passed"] = passed
        report_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if passed or not ranked_layers or len(fp8_layers) >= args.max_fp8_layers:
            print(f"[STOP-GATE {'PASS' if passed else 'BEST-EFFORT'}] Saved report -> {report_path}")
            break
        for cand in ranked_layers:
            if cand not in fp8_layers:
                fp8_layers.append(cand)
                break
if __name__ == "__main__": main()
