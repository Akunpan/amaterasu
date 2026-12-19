# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, gc, json, math, random, struct, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import is_non_jis_cjk as _is_non_jis_cjk, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
for p in (str(ROOT_DIR), str(QWEN4_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path: sys.path.insert(0, p)
AUX_LAYERS = [7, 15, 23, 31, 39]
MATH_EXTRA_TRAIN = [
    "Prove that for every integer n >= 1, sum_{k=1}^n k * (k!) = (n + 1)! - 1.",
    "Solve the Diophantine equation 15x + 21y = 6 and give all integer solutions.",
    "Find the sum of all positive divisors of 360 and their count using prime factorization.",
    "Compute the eigenvalues of [[3, 1], [1, 3]] and express A^5 in closed form.",
    "Evaluate the integral of x * ln(x) from 1 to e by integration by parts.",
    "A bag has 4 red and 6 blue balls. Two are drawn without replacement; find P(second is red | first is blue).",
    "Show that n^5 - n is divisible by 30 for every integer n.",
    "Find the shortest distance between parallel planes 2x - y + 2z = 3 and 2x - y + 2z = 12.",
    "Compute the number of ways to distribute 10 identical candies to 4 children so each gets at least 1.",
    "Determine whether sum_{n=2}^inf 1 / (n * (ln n)^2) converges using the integral test.",
    "Find all complex roots of z^4 + 4 = 0 in Cartesian form a + bi.",
    "Let f(x) = x^4 - 4x^3 + 10. Locate all inflection points and intervals of concavity.",
    "Show that if A is a real skew-symmetric matrix, every nonzero eigenvalue is purely imaginary.",
    "Compute the expected value of the maximum of two independent Uniform(0, 1) random variables.",
    "Use Euler's totient theorem to compute 3^40 mod 100.",
    "Find the area bounded by the parabola y = x^2 and the line y = 2x + 3.",
    "Prove by induction that 2^n > n^2 for all integers n >= 5.",
    "Given Markov chain P = [[0.7, 0.3], [0.4, 0.6]], find its stationary distribution.",
    "Find the coefficient of x^3 in the Maclaurin expansion of e^x / (1 - x).",
    "Show that harmonic numbers H_n are never integers for any integer n >= 2.",
    "次の方程式 x^3 - 3x - 2 = 0 を因数分解し、すべての実数解・重解を求めよ。",
    "自然数 n に対して 1^2 + 2^2 + ... + n^2 = n(n+1)(2n+1)/6 を数学的帰納法で証明せよ。",
    "2個のさいころを同時に投げるとき、目の和が 7 以上になる確率と期待値を求めよ。",
    "行列 [[2, -1], [-1, 2]] の逆行列と固有値を求めよ。",
]
MATH_EXTRA_HOLDOUT = [
    "Prove that sqrt(5) + sqrt(3) is irrational.",
    "Compute int_0^{pi/2} sin^2(x) dx and explain the half-angle identity used.",
    "Find the stationary distribution of transition matrix [[0.8, 0.2], [0.5, 0.5]].",
    "数列 a_1=1, a_{n+1}=2a_n+3 の一般項を求めよ。",
]

def _strip_think_tag(s: str) -> tuple[str, bool]:
    s = s.strip()
    if s.startswith("[THINK]"): return s[len("[THINK]") :].strip(), True
    return s, False

def build_data_splits(seed: int, max_jp_pf: int, max_onp_jp: int, max_onp_code: int, max_onp_math: int):
    from distill_bonsai_dflash5l import EN_HOLDOUT_PROMPTS, EN_TRAIN_PROMPTS
    from distill_dflash5l_align import MATH_HOLDOUT_PROMPTS, MATH_TRAIN_PROMPTS
    v5_path = USER_DATA_DIR / "distill_prompts_hybrid_v5.txt"
    onp_path = USER_DATA_DIR / "jp_stream_onpolicy_prompts.txt"
    pf_path = USER_DATA_DIR / "jp_stream_prefill.jsonl"
    cal_path = USER_DATA_DIR / "calib_3dom_hv2.jsonl"
    v5 = [x.strip() for x in v5_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    jp_v5 = v5[:550]
    code_v5 = v5[550:950]
    onp_jp_lines = [x.strip() for x in onp_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cal_code, cal_math, cal_jp = [], [], []
    if cal_path.exists():
        for line in cal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            obj = json.loads(line)
            d = str(obj.get("domain", "")).lower()
            u = str(obj.get("user") or "").strip()
            if d == "code" and u: cal_code.append((u, False))
            elif d == "math" and u: cal_math.append((u, False))
            elif d == "jp" and u: cal_jp.append((u, False))
    ho_code = (cal_code + [(_strip_think_tag(x)) for x in code_v5[-4:]] + [(x, False) for x in EN_HOLDOUT_PROMPTS[:4]])[:12]
    ho_math = (cal_math + [(x, (i % 2 == 1)) for i, x in enumerate(MATH_HOLDOUT_PROMPTS[:4])] + [(x, False) for x in MATH_EXTRA_HOLDOUT])[:12]
    ho_jp = (cal_jp + [_strip_think_tag(x) for x in onp_jp_lines[-4:]])[:12]
    tr_code_pool = [_strip_think_tag(x) for x in code_v5[:-4]] + [(x, False) for x in EN_TRAIN_PROMPTS]
    tr_jp_pool = [_strip_think_tag(x) for x in jp_v5] + [_strip_think_tag(x) for x in onp_jp_lines[:-4]]
    tr_math_pool = (
        [(x, False) for x in MATH_TRAIN_PROMPTS]
        + [(x, True) for x in MATH_TRAIN_PROMPTS[:16]]
        + [(x, False) for x in MATH_EXTRA_TRAIN]
        + [(x, True) for x in MATH_EXTRA_TRAIN[:12]]
    )
    rng = random.Random(seed)
    rng.shuffle(tr_code_pool)
    rng.shuffle(tr_jp_pool)
    rng.shuffle(tr_math_pool)
    tr_onp = (
        [("code", u, th) for u, th in tr_code_pool[:max_onp_code]]
        + [("jp", u, th) for u, th in tr_jp_pool[:max_onp_jp]]
        + [("math", u, th) for u, th in tr_math_pool[:max_onp_math]]
    )
    pf_rows: list[tuple[str, str]] = []
    with pf_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            u = str(obj.get("user") or "").strip()
            a = str(obj.get("assistant") or "").strip()
            if len(u) >= 4 and len(a) >= 24 and not _is_non_jis_cjk(a): pf_rows.append((u, a))
    pf_rows = pf_rows[:-32]
    rng.shuffle(pf_rows)
    tr_pf = pf_rows[:max_jp_pf]
    holdout_onp = [("code", u, th) for u, th in ho_code] + [("math", u, th) for u, th in ho_math] + [("jp", u, th) for u, th in ho_jp]
    return tr_onp, tr_pf, holdout_onp

class Qwen4PFlashHarvester:
    def __init__(self, ama_path: Path, ple_path: Path | None, mtp_path: Path | None, max_ctx: int = 4096):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; build qwen4 first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        mtp_b = str(mtp_path).encode("utf-8") if (mtp_path and mtp_path.exists()) else b""
        ple_b = str(ple_path).encode("utf-8") if (ple_path and ple_path.exists()) else b""
        ok = self.lib.qwen4_init_ex(str(ama_path).encode("utf-8"), ple_b, mtp_b, 4, int(max_ctx))
        if not ok: raise RuntimeError(f"qwen4_init_ex failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.n_layers = int(info[1])
        self.V = int(info[2])
        self.has_mtp = bool(mtp_b)
        self.aux_arr = (ctypes.c_int32 * len(AUX_LAYERS))(*AUX_LAYERS)
    def generate_onpolicy(self, prompt_ids: list[int], max_gen: int, stop_ids: set[int]) -> list[int]:
        if not prompt_ids: return []
        self.lib.qwen4_reset()
        ids_np = np.asarray(prompt_ids, dtype=np.int32)
        first_tok = ctypes.c_int32()
        rc = self.lib.qwen4_prefill_spec(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(prompt_ids),
            ctypes.c_float(1.05),
            ctypes.byref(first_tok),
        )
        if rc != len(prompt_ids): return []
        cur = int(first_tok.value)
        if cur in stop_ids: return []
        gen = [cur]
        dk = 3 if self.has_mtp else 0
        out_buf = (ctypes.c_int32 * 8)()
        out_n = ctypes.c_int32()
        while len(gen) < max_gen:
            rc = self.lib.qwen4_step_spec(cur, dk, ctypes.c_float(1.05), ctypes.c_float(0.0), out_buf, ctypes.byref(out_n))
            if rc <= 0 or out_n.value <= 0: break
            stopped = False
            for j in range(out_n.value):
                t = int(out_buf[j])
                if t in stop_ids:
                    stopped = True
                    break
                gen.append(t)
                cur = t
                if len(gen) >= max_gen:
                    stopped = True
                    break
            if stopped: break
        return gen
    def extract_aux_and_top16(self, full_ids: list[int], tstart: int):
        L = len(full_ids)
        if L < tstart + 8: return None
        tstart = max(1, min(tstart, L - 8))
        ids_np = np.asarray(full_ids, dtype=np.int32)
        n_aux = len(AUX_LAYERS)
        aux_np = np.empty((L, n_aux, self.H), dtype=np.uint16)
        hl_np = np.empty((L, self.H), dtype=np.uint16)
        n_log = L - tstart
        t16_i = np.empty((n_log, 16), dtype=np.int32)
        t16_v = np.empty((n_log, 16), dtype=np.float32)
        self.lib.qwen4_reset()
        rc = self.lib.qwen4_forward_aux_top16(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            tstart,
            self.aux_arr,
            n_aux,
            aux_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            t16_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t16_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != L: return None
        return aux_np, hl_np, t16_i, t16_v, tstart
    def close(self) -> None:
        try:
            self.lib.qwen4_shutdown()
        except Exception:
            pass

from _q4_common import make_rht1024_matrix, rht1024_signs, rht_int4_quant_dequant as _rht_int4_quant_dequant
def _rms_norm_std(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).type_as(x)

def _apply_rope_full(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    ang = pos.float().unsqueeze(-1) * inv_freq.view(*([1] * pos.ndim), -1)
    ang = ang.unsqueeze(-2)
    s, c = torch.sin(ang), torch.cos(ang)
    x1, x2 = xf.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).type_as(x)

class RhtLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, is_int4: bool = True, zero_init: bool = False):
        super().__init__()
        w = torch.zeros(out_f, in_f, dtype=torch.float32) if zero_init else torch.randn(out_f, in_f, dtype=torch.float32) * (in_f ** -0.5)
        self.weight = nn.Parameter(w)
        self.is_int4 = is_int4
        self.qat = False
        self.eval_quant = False
        self._cached_w: torch.Tensor | None = None
    def forward(self, x: torch.Tensor, H1024: torch.Tensor | None, sign_cache: dict[int, torch.Tensor]) -> torch.Tensor:
        if self.eval_quant and self._cached_w is not None: return F.linear(x, self._cached_w.type_as(x))
        w = self.weight
        if (self.qat or self.eval_quant) and self.is_int4 and H1024 is not None and (w.shape[1] % 1024 == 0):
            K = w.shape[1]
            if K not in sign_cache: sign_cache[K] = rht1024_signs(K, w.device)
            ratios = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76) if self.eval_quant else (1.0, 0.92, 0.84)
            wq = _rht_int4_quant_dequant(w, H1024, sign_cache[K], ratios=ratios)
            w_eff = wq if self.eval_quant else (w + (wq - w).detach())
            return F.linear(x.float(), w_eff).type_as(x)
        return F.linear(x, w.type_as(x))

class DSpineInject(nn.Module):
    def __init__(self, H: int = 2048, rank: int = 256):
        super().__init__()
        self.prev_norm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.prev_proj = RhtLinear(H, rank, is_int4=False, zero_init=False)
        self.gate_proj = RhtLinear(2 * H, rank, is_int4=False, zero_init=False)
        self.inj_proj = RhtLinear(rank, H, is_int4=False, zero_init=True)
    def forward(self, h: torch.Tensor, H1024: torch.Tensor | None, sign_cache: dict[int, torch.Tensor]) -> torch.Tensor:
        if h.shape[1] <= 1: return h
        prev = h[:, :-1, :]
        cur = h[:, 1:, :]
        g = torch.sigmoid(self.gate_proj(torch.cat([prev, cur], dim=-1), H1024, sign_cache))
        prev_r = self.prev_proj(_rms_norm_std(prev, self.prev_norm), H1024, sign_cache)
        delta = self.inj_proj(g * prev_r, H1024, sign_cache)
        out = h.clone()
        out[:, 1:, :] = cur + delta
        return out

class Q4PFlashLayer(nn.Module):
    def __init__(self, H: int = 2048, I: int = 4096, Hq: int = 16, Hkv: int = 4, D: int = 128, zero_out: bool = False):
        super().__init__()
        self.Hq = Hq
        self.Hkv = Hkv
        self.D = D
        self.input_layernorm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.post_attention_layernorm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.q_proj = RhtLinear(H, Hq * D, is_int4=True)
        self.k_proj = RhtLinear(H, Hkv * D, is_int4=True)
        self.v_proj = RhtLinear(H, Hkv * D, is_int4=True)
        self.o_proj = RhtLinear(Hq * D, H, is_int4=True, zero_init=zero_out)
        self.q_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.gate_proj = RhtLinear(H, I, is_int4=True)
        self.up_proj = RhtLinear(H, I, is_int4=True)
        self.down_proj = RhtLinear(I, H, is_int4=True, zero_init=zero_out)
    def forward(
        self,
        res: torch.Tensor,
        target_h: torch.Tensor,
        pos_ctx: torch.Tensor,
        pos_noise: torch.Tensor,
        attn_mask: torch.Tensor,
        inv_freq: torch.Tensor,
        H1024: torch.Tensor | None,
        sign_cache: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        n_blk, B, H = res.shape
        nb = n_blk * B
        h_in = _rms_norm_std(res, self.input_layernorm).view(nb, H)
        L = target_h.shape[0]
        kc = self.k_proj(target_h, H1024, sign_cache).view(L, self.Hkv, self.D)
        vc = self.v_proj(target_h, H1024, sign_cache).view(L, self.Hkv, self.D)
        kc = _apply_rope_full(_rms_norm_std(kc, self.k_norm), pos_ctx, inv_freq)
        q = self.q_proj(h_in, H1024, sign_cache).view(nb, self.Hq, self.D)
        kn = self.k_proj(h_in, H1024, sign_cache).view(nb, self.Hkv, self.D)
        vn = self.v_proj(h_in, H1024, sign_cache).view(nb, self.Hkv, self.D)
        q = _apply_rope_full(_rms_norm_std(q, self.q_norm), pos_noise, inv_freq)
        kn = _apply_rope_full(_rms_norm_std(kn, self.k_norm), pos_noise, inv_freq)
        k_all = torch.cat([kc, kn], dim=0).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
        v_all = torch.cat([vc, vn], dim=0).transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
        q_in = q.transpose(0, 1).unsqueeze(0).to(torch.bfloat16)
        attn_out = F.scaled_dot_product_attention(q_in, k_all, v_all, attn_mask=attn_mask, enable_gqa=True)
        attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(nb, self.Hq * self.D).float()
        res = res + self.o_proj(attn_out, H1024, sign_cache).view(n_blk, B, H)
        hm = _rms_norm_std(res, self.post_attention_layernorm)
        mlp_out = self.down_proj(F.silu(self.gate_proj(hm, H1024, sign_cache)) * self.up_proj(hm, H1024, sign_cache), H1024, sign_cache)
        return res + mlp_out

class Q4PFlashModel(nn.Module):
    def __init__(self, num_layers: int = 4, B: int = 7, H: int = 2048, I: int = 4096, Hq: int = 16, Hkv: int = 4, D: int = 128, dspine_rank: int = 256):
        super().__init__()
        self.num_layers = num_layers
        self.B = B
        self.H = H
        self.aux_fc = RhtLinear(5 * H, H, is_int4=True)
        self.hidden_norm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.hlast_norm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.fc_hlast = RhtLinear(H, H, is_int4=True, zero_init=False)
        self.mask_emb = nn.Parameter(torch.randn(B - 1, H, dtype=torch.float32) * 0.02)
        self.layers = nn.ModuleList([Q4PFlashLayer(H, I, Hq, Hkv, D, zero_out=False) for li in range(num_layers)])
        self.dspines = nn.ModuleList([DSpineInject(H, rank=dspine_rank) for _ in range(max(0, num_layers - 1))])
        self.norm = nn.Parameter(torch.ones(H, dtype=torch.float32))
        inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / float(D)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
    def build_target_h(self, aux_f: torch.Tensor, H1024: torch.Tensor | None, sign_cache: dict[int, torch.Tensor]) -> torch.Tensor:
        a5 = aux_f.view(-1, 5, self.H)
        a5 = a5 * torch.rsqrt(a5.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return _rms_norm_std(self.aux_fc(a5.view(-1, 5 * self.H), H1024, sign_cache), self.hidden_norm)
    def forward_blocks(
        self,
        anchor_emb: torch.Tensor,
        hlast_prev: torch.Tensor | None,
        target_h: torch.Tensor,
        pos_ctx: torch.Tensor,
        pos_noise: torch.Tensor,
        attn_mask: torch.Tensor,
        H1024: torch.Tensor | None,
        sign_cache: dict[int, torch.Tensor],
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        n_blk = anchor_emb.shape[0]
        slot0 = anchor_emb
        if hlast_prev is not None:
            slot0 = slot0 + self.fc_hlast(_rms_norm_std(hlast_prev, self.hlast_norm), H1024, sign_cache)
        masks = self.mask_emb.unsqueeze(0).expand(n_blk, -1, -1)
        res = torch.cat([slot0.unsqueeze(1), masks], dim=1)
        for li, layer in enumerate(self.layers):
            if use_ckpt and self.training:
                res = checkpoint(
                    lambda r, th: layer(r, th, pos_ctx, pos_noise, attn_mask, self.inv_freq, H1024, sign_cache),
                    res,
                    target_h,
                    use_reentrant=False,
                )
            else: res = layer(res, target_h, pos_ctx, pos_noise, attn_mask, self.inv_freq, H1024, sign_cache)
            if li < len(self.dspines): res = self.dspines[li](res, H1024, sign_cache)
        return _rms_norm_std(res[:, 1:, :], self.norm)

@torch.no_grad()
def set_quant_mode(model: Q4PFlashModel, H1024: torch.Tensor, sign_cache: dict[int, torch.Tensor], eval_quant: bool, qat: bool):
    for m in model.modules():
        if isinstance(m, RhtLinear):
            m._cached_w = None
            m.eval_quant = eval_quant
            m.qat = qat
            if eval_quant and m.is_int4 and (m.weight.shape[1] % 1024 == 0):
                K = m.weight.shape[1]
                if K not in sign_cache: sign_cache[K] = rht1024_signs(K, m.weight.device)
                m._cached_w = _rht_int4_quant_dequant(
                    m.weight, H1024, sign_cache[K], ratios=(1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76)
                ).to(torch.float32)

def build_block_mask(L: int, anchors: torch.Tensor, B: int, device: torch.device):
    n_blk = anchors.shape[0]
    m_offs = torch.arange(B, device=device)
    q_pos_flat = (anchors.unsqueeze(1) + m_offs.unsqueeze(0)).reshape(-1)
    q_blk = torch.arange(n_blk, device=device).unsqueeze(1).expand(n_blk, B).reshape(-1)
    q_anchor = anchors.unsqueeze(1).expand(n_blk, B).reshape(-1)
    t_ctx = torch.arange(L, device=device)
    ctx_ok = t_ctx.unsqueeze(0) < q_anchor.unsqueeze(1)
    noise_ok = q_blk.unsqueeze(1) == q_blk.unsqueeze(0)
    full_mask = torch.cat([ctx_ok, noise_ok], dim=1)
    return q_pos_flat, full_mask.unsqueeze(0).unsqueeze(0)

def compute_dpace_hybrid_loss(
    x_norm: torch.Tensor,
    target_toks: torch.Tensor,
    t16_ids: torch.Tensor,
    t16_vals: torch.Tensor,
    has_t16: torch.Tensor,
    is_onp: bool,
    lm_head_w: torch.Tensor,
    gamma: float = 0.85,
    smooth_a: float = 0.40,
    chunk_rows: int = 48,
):
    n_blk, km, H = x_norm.shape
    device = x_norm.device
    matches = torch.zeros((n_blk, km), device=device, dtype=torch.float32)
    x_det = x_norm.detach().reshape(-1, H)
    y_flat = target_toks.reshape(-1)
    m_flat = matches.view(-1)
    acc_cnt = 0
    with torch.no_grad():
        for i0 in range(0, x_det.shape[0], chunk_rows):
            i1 = min(x_det.shape[0], i0 + chunk_rows)
            l_det = F.linear(x_det[i0:i1].to(torch.bfloat16), lm_head_w)
            hit = l_det.argmax(dim=-1) == y_flat[i0:i1]
            m_flat[i0:i1] = hit.float()
            acc_cnt += int(hit.sum().item())
    decay = (gamma ** torch.arange(km, device=device, dtype=torch.float32)).unsqueeze(0).expand(n_blk, km)
    dpace = torch.ones((n_blk, km), device=device, dtype=torch.float32)
    for d in range(1, km): dpace[:, d] = dpace[:, d - 1] * (smooth_a + (1.0 - smooth_a) * matches[:, d - 1])
    weights = decay * dpace * has_t16.float()
    w_sum = weights.sum().clamp(min=1e-6)
    weights = weights / w_sum
    x_flat = x_norm.reshape(-1, H)
    ti_flat = t16_ids.reshape(-1, 16).clamp(0, lm_head_w.shape[0] - 1)
    tv_flat = t16_vals.reshape(-1, 16)
    ht_flat = has_t16.reshape(-1)
    w_flat = weights.reshape(-1)
    tot_loss = x_flat.new_zeros((), dtype=torch.float32)
    tot_tv06 = x_flat.new_zeros((), dtype=torch.float32)
    for i0 in range(0, x_flat.shape[0], chunk_rows):
        i1 = min(x_flat.shape[0], i0 + chunk_rows)
        wc = w_flat[i0:i1]
        htc = ht_flat[i0:i1]
        if not htc.any(): continue
        logits = F.linear(x_flat[i0:i1].to(torch.bfloat16), lm_head_w).float()
        lse = torch.logsumexp(logits, dim=-1)
        ce = lse - logits.gather(1, y_flat[i0:i1].unsqueeze(1)).squeeze(1)
        tvc = tv_flat[i0:i1]
        tic = ti_flat[i0:i1]
        p_t10 = F.softmax(tvc, dim=-1)
        g_lp10 = logits.gather(1, tic) - lse.unsqueeze(1)
        kl10 = -(p_t10 * g_lp10).sum(dim=-1)
        lse06 = torch.logsumexp(logits / 0.6, dim=-1)
        p_t06 = F.softmax(tvc / 0.6, dim=-1)
        q_t06 = torch.exp((logits.gather(1, tic) / 0.6) - lse06.unsqueeze(1))
        tv06 = 1.0 - torch.minimum(p_t06, q_t06).sum(dim=-1)
        row_l = (0.40 * kl10 + 0.40 * tv06 + 0.20 * ce) if is_onp else (0.50 * kl10 + 0.50 * tv06)
        tot_loss = tot_loss + (row_l * wc).sum()
        tot_tv06 = tot_tv06 + (tv06.detach() * wc).sum()
    return tot_loss, tot_tv06, acc_cnt / max(1, x_flat.shape[0])

def save_cache(cache_dir: Path, records: list[dict], H: int):
    cache_dir.mkdir(parents=True, exist_ok=True)
    aux_bin = cache_dir / "aux.f16"
    hl_bin = cache_dir / "hlast.f16"
    meta_rows = []
    off = 0
    with aux_bin.open("wb") as fa, hl_bin.open("wb") as fh:
        for rec in records:
            L = int(rec["ids"].shape[0])
            fa.write(rec["aux"].astype(np.uint16, copy=False).tobytes())
            fh.write(rec["hlast"].astype(np.uint16, copy=False).tobytes())
            meta_rows.append(
                {
                    "domain": rec["domain"],
                    "is_onp": bool(rec["is_onp"]),
                    "split": rec["split"],
                    "ids": rec["ids"],
                    "t16_i": rec["t16_i"],
                    "t16_v": rec["t16_v"],
                    "tstart": int(rec["tstart"]),
                    "offset": off,
                    "len": L,
                }
            )
            off += L
    torch.save({"H": H, "n_aux": len(AUX_LAYERS), "rows": meta_rows}, cache_dir / "meta.pt")

def load_cache(cache_dir: Path):
    meta = torch.load(cache_dir / "meta.pt", weights_only=False)
    H = int(meta["H"])
    n_aux = int(meta["n_aux"])
    aux_mm = np.memmap(cache_dir / "aux.f16", dtype=np.uint16, mode="r").reshape(-1, n_aux * H)
    hl_mm = np.memmap(cache_dir / "hlast.f16", dtype=np.uint16, mode="r").reshape(-1, H)
    return meta["rows"], aux_mm, hl_mm

@torch.no_grad()
def eval_holdout(
    tag: str,
    model: Q4PFlashModel,
    holdout_rows: list[dict],
    aux_mm: np.ndarray,
    hl_mm: np.ndarray,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    sl_ids_t: torch.Tensor | None,
    H1024: torch.Tensor,
    sign_cache: dict[int, torch.Tensor],
    quantized: bool = False,
):
    model.eval()
    if quantized: set_quant_mode(model, H1024, sign_cache, eval_quant=True, qat=False)
    B = model.B
    km = B - 1
    dev = embed_w.device
    d_hits = [0] * km
    d_sl_hits = [0] * km
    d_acc06 = [0.0] * km
    d_tot = [0] * km
    dom_chain = {"jp": [], "code": [], "math": []}
    dom_evict_tps = {"jp": [], "code": [], "math": []}
    verify_ms = lambda m: 3.45 + 0.66 * float(m - 1)
    draft_ms = 0.50
    try:
        for rec in holdout_rows:
            ids = rec["ids"]
            L = len(ids)
            ts = rec["tstart"]
            anchors = list(range(ts, L - B + 1, 2))
            if not anchors: continue
            anchors = anchors[:16]
            off = rec["offset"]
            aux_t = torch.from_numpy(aux_mm[off : off + L].copy()).view(torch.float16).to(dev, dtype=torch.float32)
            hl_t = torch.from_numpy(hl_mm[off : off + L].copy()).view(torch.float16).to(dev, dtype=torch.float32)
            target_h = model.build_target_h(aux_t, H1024, sign_cache)
            pos_ctx = torch.arange(L, device=dev, dtype=torch.long)
            anc_t = torch.tensor(anchors, device=dev, dtype=torch.long)
            pos_noise, attn_mask = build_block_mask(L, anc_t, B, device=dev)
            anc_ids_t = torch.from_numpy(ids[anc_t.cpu().numpy()]).to(dev, dtype=torch.long)
            anc_emb = F.embedding(anc_ids_t, embed_w).float()
            hl_prev = hl_t[anc_t - 1]
            xn = model.forward_blocks(anc_emb, hl_prev, target_h, pos_ctx, pos_noise, attn_mask, H1024, sign_cache, use_ckpt=False)
            logits = F.linear(xn.view(-1, model.H).to(torch.bfloat16), lm_head_w).float().view(len(anchors), km, -1)
            pred_full = logits.argmax(dim=-1)
            probs06 = F.softmax(logits / 0.6, dim=-1)
            if sl_ids_t is not None:
                sl_logits = logits[:, :, sl_ids_t]
                pred_sl = sl_ids_t[sl_logits.argmax(dim=-1)]
                sl_probs_max = F.softmax(sl_logits, dim=-1).amax(dim=-1).cpu().numpy()
            else:
                pred_sl = pred_full
                sl_probs_max = F.softmax(logits, dim=-1).amax(dim=-1).cpu().numpy()
            t16_i = torch.from_numpy(rec["t16_i"]).to(dev, dtype=torch.long)
            t16_v = torch.from_numpy(rec["t16_v"]).to(dev, dtype=torch.float32)
            dom = rec["domain"]
            for bi, anc in enumerate(anchors):
                tgts = ids[anc + 1 : anc + B]
                row_idx = anc - ts
                if row_idx + km > t16_i.shape[0]: continue
                na_chain = 1
                alive = True
                for d in range(km):
                    ti_d = t16_i[row_idx + d]
                    tv_d = t16_v[row_idx + d]
                    tgt_tok = int(tgts[d])
                    d_tot[d] += 1
                    if int(pred_full[bi, d].item()) == tgt_tok: d_hits[d] += 1
                    hit_sl = int(pred_sl[bi, d].item()) == tgt_tok
                    if hit_sl: d_sl_hits[d] += 1
                    p06 = F.softmax(tv_d / 0.6, dim=-1)
                    q06 = probs06[bi, d].gather(0, ti_d.clamp(0, logits.shape[-1] - 1))
                    d_acc06[d] += float(torch.minimum(p06, q06).sum().item())
                    if alive:
                        if hit_sl: na_chain += 1
                        else: alive = False
                best_k = 0
                best_rate = 1.0 / verify_ms(1)
                for k_try in range(1, km + 1):
                    exp_na = 1.0 + sum(float(np.prod(sl_probs_max[bi, :j])) for j in range(1, k_try + 1))
                    rate = exp_na / (verify_ms(1 + k_try) + draft_ms)
                    if rate > best_rate:
                        best_rate = rate
                        best_k = k_try
                na_ev = 1
                for d in range(best_k):
                    if int(pred_sl[bi, d].item()) == int(tgts[d]): na_ev += 1
                    else: break
                dom_chain[dom].append(na_chain)
                step_ms = verify_ms(1) if best_k == 0 else (verify_ms(1 + best_k) + draft_ms)
                dom_evict_tps[dom].append((na_ev * 1000.0) / step_ms)
    finally:
        if quantized: set_quant_mode(model, H1024, sign_cache, eval_quant=False, qat=False)
    d_str = " ".join(f"d{d+1}={100.0*d_hits[d]/max(1,d_tot[d]):.1f}%" for d in range(km))
    sl_str = " ".join(f"d{d+1}={100.0*d_sl_hits[d]/max(1,d_tot[d]):.1f}%" for d in range(km))
    a06_str = ",".join(f"{d_acc06[d]/max(1,d_tot[d]):.3f}" for d in range(km))
    tau_jp = float(np.mean(dom_chain["jp"])) if dom_chain["jp"] else 1.0
    tau_cd = float(np.mean(dom_chain["code"])) if dom_chain["code"] else 1.0
    tau_mt = float(np.mean(dom_chain["math"])) if dom_chain["math"] else 1.0
    tps_jp = float(np.mean(dom_evict_tps["jp"])) if dom_evict_tps["jp"] else 0.0
    tps_cd = float(np.mean(dom_evict_tps["code"])) if dom_evict_tps["code"] else 0.0
    tps_mt = float(np.mean(dom_evict_tps["math"])) if dom_evict_tps["math"] else 0.0
    print(f"  [EVAL {tag}] Full: {d_str}")
    print(f"               24K : {sl_str} | acc06=({a06_str})")
    print(
        f"               SL-Chain tau: JP={tau_jp:.2f} (~{tps_jp:.0f} tok/s) | "
        f"Code={tau_cd:.2f} (~{tps_cd:.0f} tok/s) | Math={tau_mt:.2f} (~{tps_mt:.0f} tok/s)"
    )
    return {
        "d1": 100.0 * d_hits[0] / max(1, d_tot[0]),
        "d2": 100.0 * d_hits[1] / max(1, d_tot[1]) if km >= 2 else 0.0,
        "tau_jp": tau_jp,
        "tau_code": tau_cd,
        "tau_math": tau_mt,
        "tps_jp": tps_jp,
        "tps_code": tps_cd,
        "tps_math": tps_mt,
    }

def main() -> None:
    ap = argparse.ArgumentParser(description="Q4-PFlash Lite Step 1: 4L Dense + DSpine + Aux [7,15,23,31,39]")
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--mtp", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32-mtp1l.amamtp"))
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--shortlist", default=str(USER_DATA_DIR / "qwen4_shortlist_ja_lora_24k_i4.bin"))
    ap.add_argument("--cache-dir", default=str(USER_DATA_DIR / "q4_pflash_cache"))
    ap.add_argument("--out-ckpt", default=str(USER_DATA_DIR / "q4_pflash_lite_ckpt.pt"))
    ap.add_argument("--skip-harvest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--block-size", type=int, default=7)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--intermediate-size", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=320)
    ap.add_argument("--max-gen", type=int, default=160)
    ap.add_argument("--max-jp-pf", type=int, default=2400)
    ap.add_argument("--max-onp-jp", type=int, default=240)
    ap.add_argument("--max-onp-code", type=int, default=220)
    ap.add_argument("--max-onp-math", type=int, default=140)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--qat-steps", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--n-blk", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.smoke:
        args.cache_dir = str(USER_DATA_DIR / "q4_pflash_smoke_cache")
        args.out_ckpt = str(USER_DATA_DIR / "q4_pflash_lite_smoke.pt")
        args.max_jp_pf = 16
        args.max_onp_jp = 4
        args.max_onp_code = 4
        args.max_onp_math = 4
        args.max_gen = 48
        args.max_seq_len = 160
        args.steps = 24
        args.qat_steps = 8
    if not args.model_dir:
        snaps = [d for d in sorted((HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots").glob("*")) if (d / "config.json").exists()]
        if not snaps: raise FileNotFoundError("Pass --model-dir to Qwen4 HF snapshot")
        hf_dir = snaps[-1]
    else: hf_dir = Path(args.model_dir)
    from qwen4_server import Qwen4ServingTokenizer
    tok = Qwen4ServingTokenizer(hf_dir)
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    stop_ids = {eos_id, tok.special_to_id.get("<|endoftext|>", eos_id), 248046, 248044}
    cache_dir = Path(args.cache_dir)
    if not args.skip_harvest:
        tr_onp, tr_pf, ho_onp = build_data_splits(args.seed, args.max_jp_pf, args.max_onp_jp, args.max_onp_code, args.max_onp_math)
        print(f"[DATA] OnPolicy train={len(tr_onp)} + Prefill JP={len(tr_pf)} | Holdout={len(ho_onp)}")
        t0 = time.perf_counter()
        harv = Qwen4PFlashHarvester(
            Path(args.ama),
            Path(args.ple) if args.ple else None,
            Path(args.mtp) if args.mtp else None,
            max_ctx=max(4096, args.max_seq_len + 64),
        )
        records: list[dict] = []
        tot_toks = 0
        ho_iter = ho_onp[::4] if args.smoke else ho_onp
        for idx, (dom, prompt, use_th) in enumerate(ho_iter, 1):
            p_ids = tok.render_chat_ids([{"role": "user", "content": prompt}], enable_thinking=use_th)
            gen_ids = harv.generate_onpolicy(p_ids, min(args.max_gen, args.max_seq_len - len(p_ids) - 1), stop_ids)
            full = (p_ids + gen_ids + [eos_id])[: args.max_seq_len]
            res = harv.extract_aux_and_top16(full, max(1, len(p_ids) - 1))
            if res is not None:
                aux_np, hl_np, t16_i, t16_v, ts = res
                records.append(
                    {
                        "domain": dom,
                        "is_onp": True,
                        "split": "holdout",
                        "ids": np.asarray(full, dtype=np.int32),
                        "aux": aux_np,
                        "hlast": hl_np,
                        "t16_i": t16_i,
                        "t16_v": t16_v,
                        "tstart": ts,
                    }
                )
                tot_toks += len(full)
        print(f"  [HARVEST holdout] {len(records)} seqs ({tot_toks} toks) in {time.perf_counter()-t0:.1f}s")
        onp_cnt = 0
        for idx, (dom, prompt, use_th) in enumerate(tr_onp, 1):
            p_ids = tok.render_chat_ids([{"role": "user", "content": prompt}], enable_thinking=use_th)
            if len(p_ids) + 16 >= args.max_seq_len: continue
            gen_ids = harv.generate_onpolicy(p_ids, min(args.max_gen, args.max_seq_len - len(p_ids) - 1), stop_ids)
            if len(gen_ids) < 12: continue
            full = (p_ids + gen_ids + [eos_id])[: args.max_seq_len]
            res = harv.extract_aux_and_top16(full, max(1, len(p_ids) - 1))
            if res is not None:
                aux_np, hl_np, t16_i, t16_v, ts = res
                records.append(
                    {
                        "domain": dom,
                        "is_onp": True,
                        "split": "train",
                        "ids": np.asarray(full, dtype=np.int32),
                        "aux": aux_np,
                        "hlast": hl_np,
                        "t16_i": t16_i,
                        "t16_v": t16_v,
                        "tstart": ts,
                    }
                )
                tot_toks += len(full)
                onp_cnt += 1
            if idx % 100 == 0 or idx == len(tr_onp):
                print(f"  [HARVEST on-policy] {idx}/{len(tr_onp)} kept={onp_cnt} total_toks={tot_toks:,} ({time.perf_counter()-t0:.1f}s)")
        pf_cnt = 0
        for idx, (u, a) in enumerate(tr_pf, 1):
            p_ids = tok.render_chat_ids([{"role": "user", "content": u}], enable_thinking=False)
            a_ids = tok.tokenize_segment(a, allow_special=False) + [eos_id]
            full = (p_ids + a_ids)[: args.max_seq_len]
            if len(full) < len(p_ids) + 12: continue
            res = harv.extract_aux_and_top16(full, max(1, len(p_ids) - 1))
            if res is not None:
                aux_np, hl_np, t16_i, t16_v, ts = res
                records.append(
                    {
                        "domain": "jp",
                        "is_onp": False,
                        "split": "train",
                        "ids": np.asarray(full, dtype=np.int32),
                        "aux": aux_np,
                        "hlast": hl_np,
                        "t16_i": t16_i,
                        "t16_v": t16_v,
                        "tstart": ts,
                    }
                )
                tot_toks += len(full)
                pf_cnt += 1
            if idx % 250 == 0 or idx == len(tr_pf):
                print(f"  [HARVEST prefill] {idx}/{len(tr_pf)} kept={pf_cnt} total_toks={tot_toks:,} ({time.perf_counter()-t0:.1f}s)")
        harv.close()
        del harv
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        samp_aux = np.frombuffer(records[0]["aux"].tobytes(), dtype=np.float16).astype(np.float32).reshape(-1, len(AUX_LAYERS), 2048)
        slot_rms = np.sqrt(np.mean(samp_aux ** 2, axis=(0, 2)))
        print(f"[AUX SANITY] slots={AUX_LAYERS} rms={[round(float(x), 4) for x in slot_rms]}")
        assert np.all(slot_rms > 1e-3) and np.all(np.isfinite(slot_rms)), f"Aux capture norm anomaly: {slot_rms}"
        save_cache(cache_dir, records, 2048)
        print(f"[PHASE 1 DONE] Saved {len(records)} seqs ({tot_toks:,} toks) -> {cache_dir} in {time.perf_counter()-t0:.1f}s")
        del records
        gc.collect()
    all_rows, aux_mm, hl_mm = load_cache(cache_dir)
    tr_rows = [r for r in all_rows if r["split"] == "train" and len(r["ids"]) >= r["tstart"] + args.block_size + 2]
    ho_rows = [r for r in all_rows if r["split"] == "holdout" and len(r["ids"]) >= r["tstart"] + args.block_size + 2]
    print(f"[PHASE 2 LOADED] train={len(tr_rows)} | holdout={len(ho_rows)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    from distill_qwen4_mtp import _load_hf_tensors
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    del hf_t
    torch.cuda.empty_cache()
    sl_ids_t = None
    sl_path = Path(args.shortlist)
    if sl_path.exists():
        raw_sl = sl_path.read_bytes()
        if len(raw_sl) >= 32 and raw_sl[:8] == b"E4SLI400":
            vs_sl = struct.unpack("<I", raw_sl[8:12])[0]
            sl_ids_t = torch.from_numpy(np.frombuffer(raw_sl, dtype=np.int32, count=vs_sl, offset=32).copy()).to(dev, dtype=torch.long)
    H1024 = make_rht1024_matrix(dev)
    sign_cache: dict[int, torch.Tensor] = {}
    model = Q4PFlashModel(
        num_layers=args.n_layers,
        B=args.block_size,
        H=2048,
        I=args.intermediate_size,
        Hq=16,
        Hkv=4,
        D=128,
        dspine_rank=256,
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL Q4-PFlash Lite] L={args.n_layers} B={args.block_size} (K={args.block_size-1}) I={args.intermediate_size} | params={n_params/1e6:.2f}M")
    jp_onp_b = [r for r in tr_rows if r["is_onp"] and r["domain"] == "jp"]
    cd_onp_b = [r for r in tr_rows if r["is_onp"] and r["domain"] == "code"]
    mt_onp_b = [r for r in tr_rows if r["is_onp"] and r["domain"] == "math"]
    jp_pf_b = [r for r in tr_rows if not r["is_onp"]]
    buckets = [(jp_onp_b, 0.30), (cd_onp_b, 0.25), (mt_onp_b, 0.20), (jp_pf_b, 0.25)]
    def pick_row():
        u = rng.random()
        acc = 0.0
        for b, w in buckets:
            acc += w
            if u <= acc and b: return rng.choice(b)
        for b, _ in buckets:
            if b: return rng.choice(b)
        return rng.choice(tr_rows)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    qat_start = max(1, args.steps - args.qat_steps + 1)
    B = args.block_size
    km = B - 1
    best_score = -1.0
    best_sd = None
    torch.cuda.reset_peak_memory_stats()
    t_tr = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        use_qat = step >= qat_start
        if step == qat_start:
            set_quant_mode(model, H1024, sign_cache, eval_quant=False, qat=True)
            print(f"  [QAT START step={step}] Enabled 3-ratio RHT-1024 INT4 STE")
        warm = min(80, max(5, args.steps // 15))
        if step <= warm: lr_c = args.lr * float(step) / float(warm)
        else:
            prog = float(step - warm) / float(max(1, args.steps - warm))
            lr_c = args.lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups: pg["lr"] = lr_c
        opt.zero_grad(set_to_none=True)
        loss_acc, tv_acc, a1_acc = 0.0, 0.0, 0.0
        for _ in range(args.grad_accum):
            rec = pick_row()
            ids = rec["ids"]
            L = len(ids)
            ts = rec["tstart"]
            cands = list(range(ts, L - B + 1))
            if len(cands) >= args.n_blk:
                stride = max(1, len(cands) // args.n_blk)
                off_s = rng.randint(0, max(0, stride - 1))
                anchors = cands[off_s::stride][: args.n_blk]
                while len(anchors) < args.n_blk:
                    anchors.append(rng.choice(cands))
            else: anchors = [rng.choice(cands) for _ in range(args.n_blk)]
            anchors = sorted(anchors)
            ro = rec["offset"]
            aux_t = torch.from_numpy(aux_mm[ro : ro + L].copy()).view(torch.float16).to(dev, dtype=torch.float32)
            hl_t = torch.from_numpy(hl_mm[ro : ro + L].copy()).view(torch.float16).to(dev, dtype=torch.float32)
            target_h = model.build_target_h(aux_t, H1024, sign_cache)
            pos_ctx = torch.arange(L, device=dev, dtype=torch.long)
            anc_t = torch.tensor(anchors, device=dev, dtype=torch.long)
            pos_noise, attn_mask = build_block_mask(L, anc_t, B, device=dev)
            anc_ids_t = torch.from_numpy(ids[anc_t.cpu().numpy()]).to(dev, dtype=torch.long)
            anc_emb = F.embedding(anc_ids_t, embed_w).float()
            hl_prev = hl_t[anc_t - 1]
            xn = model.forward_blocks(anc_emb, hl_prev, target_h, pos_ctx, pos_noise, attn_mask, H1024, sign_cache, use_ckpt=True)
            offs = np.arange(1, B)[None, :] + np.asarray(anchors)[:, None]
            tgts = torch.from_numpy(ids[offs]).to(dev, dtype=torch.long)
            row_offs = offs - 1 - ts
            valid_m = (row_offs >= 0) & (row_offs < rec["t16_i"].shape[0])
            safe_r = np.clip(row_offs, 0, rec["t16_i"].shape[0] - 1)
            ti = torch.from_numpy(rec["t16_i"][safe_r]).to(dev, dtype=torch.long)
            tv = torch.from_numpy(rec["t16_v"][safe_r]).to(dev, dtype=torch.float32)
            ht = torch.from_numpy(valid_m).to(dev)
            l_val, tv_val, a1_val = compute_dpace_hybrid_loss(xn, tgts, ti, tv, ht, bool(rec["is_onp"]), lm_head_w)
            if torch.isnan(l_val): raise RuntimeError(f"NaN detected at step {step}")
            (l_val / float(args.grad_accum)).backward()
            loss_acc += float(l_val.item()) / float(args.grad_accum)
            tv_acc += float(tv_val.item()) / float(args.grad_accum)
            a1_acc += a1_val / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % max(8, args.steps // 12) == 0 or step == args.steps:
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [PFLASH {step:4d}/{args.steps}] qat={int(use_qat)} lr={lr_c:.2e} "
                f"loss={loss_acc:.4f} tv06={tv_acc:.4f} a1={a1_acc:.3f} vram={vram_gb:.2f}GB ({time.perf_counter()-t_tr:.0f}s)"
            )
        eval_iv = 12 if args.smoke else 400
        if step == args.steps or step % eval_iv == 0:
            ev = eval_holdout(
                f"s{step}-{'QAT' if use_qat else 'FP32'}",
                model,
                ho_rows,
                aux_mm,
                hl_mm,
                embed_w,
                lm_head_w,
                sl_ids_t,
                H1024,
                sign_cache,
                quantized=use_qat,
            )
            score = 0.45 * ev["tps_jp"] + 0.35 * ev["tps_code"] + 0.20 * ev["tps_math"]
            if score > best_score:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"    -> *NEW BEST expected score={best_score:.1f} tok/s")
    if best_sd is not None: model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    final_ev = eval_holdout("FINAL-INT4", model, ho_rows, aux_mm, hl_mm, embed_w, lm_head_w, sl_ids_t, H1024, sign_cache, quantized=True)
    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "num_layers": args.n_layers,
                "block_size": args.block_size,
                "H": 2048,
                "I": args.intermediate_size,
                "Hq": 16,
                "Hkv": 4,
                "D": 128,
                "dspine_rank": 256,
                "aux_layers": AUX_LAYERS,
            },
            "state_dict": best_sd or {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "final_eval": final_ev,
        },
        out_ckpt,
    )
    print(f"[SAVED] Checkpoint -> {out_ckpt}")
    go_jp = final_ev["tps_jp"] > 395.0
    go_cd = final_ev["tps_code"] > 450.0
    print(
        f"[GO/NO-GO GATE] Est-JP={final_ev['tps_jp']:.0f} tok/s (target >395, OptionA=360) | "
        f"Est-Code={final_ev['tps_code']:.0f} tok/s (target >450, OptionA=415) -> "
        f"{'GO to Step 2 (CUDA integration)!' if (go_jp or go_cd) else 'NO-GO (tune Step 1 before writing CUDA)'}"
    )
if __name__ == "__main__": main()
