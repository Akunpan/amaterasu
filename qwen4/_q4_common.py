# -*- coding: utf-8 -*-
from __future__ import annotations
import ctypes, json, random, re, sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
BIN_DIR = WORKSPACE_DIR / "bin"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = BIN_DIR / "amaterasu_qwen4.dll"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
_CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")
_I32P, _U16P, _F32P, _F64P = (
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_double),
)
_DLL_SIGS = {
    "qwen4_init": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32], ctypes.c_int),
    "qwen4_init_ex": ([ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32], ctypes.c_int),
    "qwen4_reset": ([], None),
    "qwen4_shutdown": ([], None),
    "qwen4_get_info": ([_I32P], ctypes.c_int),
    "qwen4_forward_hidden": ([_I32P, ctypes.c_int32, _U16P], ctypes.c_int),
    "qwen4_forward_logits": ([_I32P, ctypes.c_int32, ctypes.c_int32, _F32P], ctypes.c_int),
    "qwen4_forward_greedy": ([_I32P, ctypes.c_int32, ctypes.c_float, _I32P], ctypes.c_int),
    "qwen4_prefill_spec": ([_I32P, ctypes.c_int32, ctypes.c_float, _I32P], ctypes.c_int),
    "qwen4_step_spec": ([ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float, _I32P, _I32P], ctypes.c_int),
    "qwen4_prefill_top16": ([_I32P, ctypes.c_int32, ctypes.c_int32, _I32P, _F32P, _F64P, _I32P], ctypes.c_int),
    "qwen4_forward_aux_top16": ([_I32P, ctypes.c_int32, ctypes.c_int32, _I32P, ctypes.c_int32, _U16P, _U16P, _I32P, _F32P], ctypes.c_int),
    "qwen4_dump_mtp_features": ([_I32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _U16P, _I32P, _F32P, _I32P, _I32P, ctypes.c_int32], ctypes.c_int),
}

def load_qwen4_dll(dll_path: str | Path = DLL_PATH) -> ctypes.CDLL:
    p = Path(dll_path)
    if not p.exists(): raise FileNotFoundError(f"Missing {p}; run qwen4/qwen4_portable.py build first.")
    lib = ctypes.CDLL(str(p))
    for name, (argtypes, restype) in _DLL_SIGS.items():
        if hasattr(lib, name):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype
    return lib

def qwen4_dll_info(lib: ctypes.CDLL, n: int = 16) -> list[int]:
    buf = (ctypes.c_int32 * n)()
    lib.qwen4_get_info(buf)
    return [int(buf[i]) for i in range(n)]

def qwen4_init_dll(ama_path: str | Path, ple_path: str | Path | None = None, mtp_path: str | Path | None = None, kv_bits: int = 4, max_ctx: int = 4096, dll_path: str | Path = DLL_PATH, use_ex: bool = False) -> tuple[ctypes.CDLL, list[int]]:
    lib = load_qwen4_dll(dll_path)
    a_b = str(ama_path).encode("utf-8")
    p_b = str(ple_path).encode("utf-8") if ple_path else b""
    if use_ex or mtp_path is not None:
        m_b = str(mtp_path).encode("utf-8") if mtp_path else b""
        ok = lib.qwen4_init_ex(a_b, p_b, m_b, int(kv_bits), int(max_ctx))
    else: ok = lib.qwen4_init(a_b, p_b, int(kv_bits), int(max_ctx))
    if not ok: raise RuntimeError(f"qwen4_init failed for {ama_path}")
    return lib, qwen4_dll_info(lib)

def resolve_hf_dir(model_dir: str | None) -> Path:
    if model_dir: return Path(model_dir)
    snaps = [
        d for d in sorted((HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots").glob("*"))
        if (d / "config.json").exists()
        and ((d / "tokenizer.json").exists() or (d / "tokenizer-compat" / "tokenizer.json").exists())
        and any(d.glob("*.safetensors"))
    ]
    if not snaps:
        raise FileNotFoundError("Missing complete Qwen4-35B-A3B HF snapshot in workspace/hf_cache; pass --model-dir.")
    return max(snaps, key=lambda d: len(list(d.glob("*.safetensors"))))

def load_hf_tensors(hf_dir: Path, lora_spec: str | None, dev: str, mtp_hf_dir: Path | None = None):
    import torch
    from safetensors import safe_open
    from qwen4_portable import _attach_lora_merger, _norm_key
    locs: dict[str, tuple[Path, str]] = {}
    for sf in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                nk = _norm_key(k)
                if nk.startswith("mtp.") or nk in ("model.embed_tokens.weight", "lm_head.weight"): locs[nk] = (sf, k)
    if mtp_hf_dir is not None:
        ovr = 0
        for sf in sorted(mtp_hf_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    nk = _norm_key(k)
                    if nk.startswith("mtp."):
                        locs[nk] = (sf, k)
                        ovr += 1
        print(f"[MTP OVERRIDE] Loaded {ovr} mtp.* tensor mappings from {mtp_hf_dir}")
    def lt_raw(nk: str):
        sf_p, ok_k = locs[nk]
        with safe_open(str(sf_p), framework="pt", device=dev) as f:
            return f.get_tensor(ok_k)
    lt_merged, _ = _attach_lora_merger(lt_raw, lora_spec, 1.0, dev)
    return {nk: (lt_merged(nk) if nk == "lm_head.weight" else lt_raw(nk)).to(dev, dtype=torch.bfloat16) for nk in locs}

def is_non_jis_cjk(text: str) -> bool:
    for ch in text:
        if 0x4E00 <= ord(ch) <= 0x9FFF:
            try:
                ch.encode("cp932")
            except UnicodeEncodeError:
                return True
    return False

def is_non_jis_cjk_piece(piece: str) -> bool:
    if not piece or not _CJK_RE.search(piece): return False
    for ch in _CJK_RE.findall(piece):
        for enc in ("cp932", "euc_jis_2004", "shift_jis_2004"):
            try:
                ch.encode(enc)
                break
            except UnicodeEncodeError:
                continue
        else: return True
    return False

def _iter_jsonl(path: Path):
    if not path.exists(): return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def load_ja_samples(jsonl_path: Path, max_samples: int, seed: int) -> list[tuple[str, str]]:
    rows = []
    for obj in _iter_jsonl(jsonl_path):
        u, a = str(obj.get("user") or "").strip(), str(obj.get("assistant") or "").strip()
        if len(u) >= 4 and len(a) >= 12 and not is_non_jis_cjk(a): rows.append((u, a))
    random.Random(seed).shuffle(rows)
    return rows[:max_samples]

def load_anchor_samples(calib_path: Path, max_samples: int, seed: int) -> list[tuple[str, str]]:
    rows = []
    for obj in _iter_jsonl(calib_path):
        if str(obj.get("domain") or "").lower() not in ("code", "math"): continue
        u = str(obj.get("user") or obj.get("prompt") or "").strip()
        a = str(obj.get("assistant") or obj.get("text") or "").strip()
        if len(u) >= 4 and len(a) >= 12: rows.append((u, a))
    random.Random(seed + 1).shuffle(rows)
    return rows[:max_samples]

def rht_signs(K: int, dev: str):
    import torch
    ks = torch.arange(K, device=dev, dtype=torch.int64)
    h = ((ks * 0x9E3779B1) & 0xFFFFFFFF) ^ (((ks * 0x9E3779B1) & 0xFFFFFFFF) >> 16)
    return torch.where((h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)

def rht_i4_ste(w, H_mat, signs, block_size: int):
    import torch
    wf = w.float()
    N, K = wf.shape
    rot = ((wf * signs).view(N, K // block_size, block_size) @ H_mat).view(N, K // 64, 64)
    sc = rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = torch.round(rot / sc).clamp(-8, 7) * sc
    inv = (q.view(N, K // block_size, block_size) @ H_mat).view(N, K) * signs
    return wf + (inv - wf).detach()

def rms_norm(x, w, eps: float = 1e-6):
    import torch
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)

def rmsnorm_1pw(x, w, eps: float = 1e-6):
    import torch
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)

def rotate_half(x):
    import torch
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rope_neox(x, pos, theta: float = 10000000.0):
    import torch
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = (pos.float().unsqueeze(-1) * inv_freq).unsqueeze(-2)
    cos, sin = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

def apply_rope_partial(x, pos, rot: int = 64, theta: float = 10000000.0):
    import torch
    half = rot // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, device=x.device, dtype=torch.float32) / float(rot)))
    ang = (pos.float().unsqueeze(-1) * inv_freq).unsqueeze(-2)
    cos, sin = torch.cos(ang).to(x.dtype), torch.sin(ang).to(x.dtype)
    xr, xp = x[..., :rot], x[..., rot:]
    x1, x2 = xr[..., :half], xr[..., half:]
    return torch.cat((torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1), xp), dim=-1)

def grouped_conv_step(x, base, delta, block_size: int = 8, group_size: int = 16, taps: int = 2):
    import torch, torch.nn.functional as F
    s, h = x.shape
    ng = h // group_size
    blocks = x.view(s, ng, group_size)
    coeff = base.view(1, taps, ng, group_size) + delta.unsqueeze(-1)
    out = coeff[:, 0] * blocks
    pos = torch.arange(s, device=x.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((pos >= tap).view(-1, 1, 1), shifted, torch.zeros_like(shifted))
        out = out + coeff[:, tap] * shifted
    return out.reshape(s, h)

def grouped_conv_batched(x, base, delta, group_size: int = 16):
    import torch
    b_blk, s, h = x.shape
    ng = h // group_size
    blocks = x.view(b_blk, s, ng, group_size)
    coeff = base.view(1, 1, 2, ng, group_size) + delta.unsqueeze(-1)
    out = coeff[:, :, 0] * blocks
    shifted = torch.zeros_like(blocks)
    shifted[:, 1:] = blocks[:, :-1]
    return (out + coeff[:, :, 1] * shifted).reshape(b_blk, s, h)

import torch
import torch.nn as nn
import torch.nn.functional as F

def make_rht1024_matrix(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    for _ in range(9):
        H = torch.kron(H, torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32))
    return H * (1024.0 ** -0.5)

def rht1024_signs(K: int, device: torch.device) -> torch.Tensor:
    ks = torch.arange(K, device=device, dtype=torch.int64)
    h = (ks * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return torch.where((h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)

@torch.no_grad()
def rht_int4_quant_dequant(w: torch.Tensor, H1024: torch.Tensor, signs: torch.Tensor | None = None, ratios=(1.0, 0.92, 0.84)) -> torch.Tensor:
    N, K = w.shape
    wf = w.to(torch.float32)
    if signs is None:
        signs = rht1024_signs(K, w.device)
    w_rot = ((wf * signs).view(N, K // 1024, 1024) @ H1024).view(N, K)
    wg = w_rot.view(N, K // 64, 64)
    am = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    be = torch.full((N, K // 64, 1), float("inf"), device=w.device, dtype=torch.float32)
    bs = am / 7.0
    for r in ratios:
        sc = (am * r) / 7.0
        q = torch.clamp(torch.round(wg / sc), -8, 7)
        err = (wg - q * sc).pow(2).mean(dim=-1, keepdim=True)
        m = err < be
        be = torch.where(m, err, be)
        bs = torch.where(m, sc, bs)
    qd = (torch.clamp(torch.round(wg / bs), -8, 7) * bs).view(N, K)
    return ((qd.view(N, K // 1024, 1024) @ H1024.T).view(N, K) * signs).to(w.dtype)

def ste_rht_int4(w: torch.Tensor, H1024: torch.Tensor, signs: torch.Tensor | None = None) -> torch.Tensor:
    return w + (rht_int4_quant_dequant(w, H1024, signs) - w).detach()

@torch.no_grad()
def fp8_quant_dequant(w: torch.Tensor) -> torch.Tensor:
    return w.to(torch.float8_e4m3fn).to(w.dtype)

def ste_fp8(w: torch.Tensor) -> torch.Tensor:
    return w + (fp8_quant_dequant(w) - w).detach()
