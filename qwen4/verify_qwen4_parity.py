# -*- coding: utf-8 -*-
from __future__ import annotations
import ctypes, json, math, os, subprocess, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import save_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import rotate_half, load_qwen4_dll
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
BIN_DIR = ROOT_DIR / "workspace" / "bin"
TEST_DIR = ROOT_DIR / "workspace" / "userdata" / "qwen4_parity_test"
if str(QWEN4_DIR) not in sys.path: sys.path.insert(0, str(QWEN4_DIR))
from qwen4_portable import apply_rht_to_weight, make_rht_matrix, quant_rht_i4  # noqa: E402
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007

def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64

def _is_prime(v: int) -> bool:
    if v < 2: return False
    if v % 2 == 0: return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0: return False
    return True

def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p

class RefRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.group_size is not None: xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None: out = out.flatten(-2)
        return (out * (1.0 + self.weight.float())).type_as(x)

class RefRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.activation = activation
    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight.float() * out
        g = torch.sigmoid(gate.float()) if self.activation == "sigmoid" else F.silu(gate.float())
        return (out * g).type_as(x)

def apply_rope_partial(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot = cos.shape[-1]
    q_r, q_n = q[..., :rot], q[..., rot:]
    q_r = q_r * cos + rotate_half(q_r) * sin
    return torch.cat((q_r, q_n), dim=-1)

class RefGatedResidual(nn.Module):
    def __init__(self, cfg: dict, use_combine: bool = True):
        super().__init__()
        self.hc_count = cfg["hc_count"]
        self.hidden_size = cfg["hidden_size"]
        hc_h = self.hc_count * self.hidden_size
        self.hc_norm = RefRMSNorm(hc_h, group_size=self.hidden_size, eps=cfg["rms_norm_eps"])
        self.input_mix_weight_down = nn.Linear(hc_h, cfg["hc_lowrank"], bias=False)
        self.input_mix_weight_up = nn.Linear(cfg["hc_lowrank"], hc_h, bias=False)
        self.block_inject_weight = nn.Linear(hc_h, self.hc_count, bias=False) if use_combine else None
    def forward(self, hyper_input: torch.Tensor):
        hn = self.hc_norm(hyper_input)
        w_down = F.silu(self.input_mix_weight_down(hn) / self.hc_count)
        w_up = torch.sigmoid(self.input_mix_weight_up(w_down)).unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (w_up * hn.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None: return mixed
        inj = 2.0 * torch.sigmoid(self.block_inject_weight(hn) / self.hc_count)
        return mixed, hyper_input, inj

class RefNGramEmbedding(nn.Module):
    def __init__(self, cfg: dict, ple_layer_index: int = 0):
        super().__init__()
        self.ngram_size = cfg["ngram_size"]
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = cfg["heads_per_ngram"]
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = cfg["eos_token_id"]
        head_dim = cfg["ple_embed_dim"] // self.ngram_heads
        max_long = (1 << 63) - 1
        mult_max = max_long // cfg["vocab_size"]
        half_bound = max(1, mult_max // 2)
        base_seed = cfg["seed"] + _PRIME_1 * ple_layer_index
        mults = [2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1 for i in range(self.ngram_size)]
        self.register_buffer("layer_multipliers", torch.tensor(mults, dtype=torch.long))
        vsizes, offs, tot = [], [], 0
        for h in range(self.ngram_heads):
            sz = _find_nth_prime_after(cfg["ngram_vocab_size_base"] - 1, ple_layer_index * self.ngram_heads + h + 1)
            vsizes.append(sz)
            offs.append(tot)
            tot += sz
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(vsizes, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offs, dtype=torch.long))
        div = cfg["make_ngram_vocab_size_divisible_by"]
        padded = math.ceil(tot / div) * div
        self.ngram_embedding = nn.Embedding(padded, head_dim)
    def _shift_right_ignore_eos(self, token_ids: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0: return token_ids
        bs, sl = token_ids.shape
        pos = torch.arange(sl, device=token_ids.device, dtype=torch.long)
        eos_pos = torch.where(token_ids == self.eos_token_id, pos, -1)
        prev_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((bs, 1), -1), prev_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos.unsqueeze(0) - seg_start
        src_pos = pos - shift
        shifted = token_ids.gather(1, src_pos.clamp_min(0).unsqueeze(0).expand(bs, -1))
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bs, sl = input_ids.shape
        prev = input_ids.new_full((bs, self.context_len), self.eos_token_id)
        hist = torch.cat([prev, input_ids.long()], dim=-1)
        shifts = [self._shift_right_ignore_eos(hist, s) for s in range(self.ngram_size)]
        blocks = []
        for ng in range(2, self.ngram_size + 1):
            s0 = (ng - 2) * self.heads_per_ngram
            s1 = s0 + self.heads_per_ngram
            mixed = shifts[0] * self.layer_multipliers[0]
            for p in range(1, ng): mixed = torch.bitwise_xor(mixed, shifts[p] * self.layer_multipliers[p])
            hv = self.ngram_heads_vocab_sizes[s0:s1].view(1, 1, -1)
            ho = self.ngram_heads_offsets[s0:s1].view(1, 1, -1)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), hv) + ho)
        nids = torch.cat(blocks, dim=-1)[:, -sl:]
        return self.ngram_embedding(nids).flatten(-2)

class RefPLELayer(nn.Module):
    def __init__(self, cfg: dict, ple_layer_index: int = 0):
        super().__init__()
        self.hidden_size = cfg["hidden_size"]
        self.hc_count = cfg["hc_count"]
        hc_h = self.hidden_size * self.hc_count
        self.ple_embedding = RefNGramEmbedding(cfg, ple_layer_index)
        self.key_proj = nn.Linear(cfg["ple_embed_dim"], hc_h, bias=False)
        self.value_proj = nn.Linear(cfg["ple_embed_dim"], self.hidden_size, bias=False)
        self.norm_key = RefRMSNorm(hc_h, group_size=self.hidden_size, eps=cfg["rms_norm_eps"])
        self.norm_query = RefRMSNorm(hc_h, group_size=self.hidden_size, eps=cfg["rms_norm_eps"])
        self.norm_conv = RefRMSNorm(hc_h, group_size=self.hidden_size, eps=cfg["rms_norm_eps"])
        k = cfg["ple_conv_kernel_size"]
        dil = cfg["ngram_size"]
        self.conv1d = nn.Conv1d(hc_h, hc_h, kernel_size=k, groups=hc_h, dilation=dil, bias=False)
    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.ple_embedding(input_ids)
        kn = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.hc_count, self.hidden_size))
        val = self.value_proj(emb)
        qn = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * val.unsqueeze(-2)
        gvn = self.norm_conv(gv.flatten(-2))
        gv = gv.flatten(-2)
        pad = (self.conv1d.kernel_size[0] - 1) * self.conv1d.dilation[0]
        x = F.pad(gvn.transpose(1, 2), (pad, 0))
        conv = F.silu(self.conv1d(x)).transpose(1, 2)
        return gv + conv

class RefGatedDeltaNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.H = cfg["hidden_size"]
        self.Hk = cfg["linear_num_key_heads"]
        self.Hv = cfg["linear_num_value_heads"]
        self.dk = cfg["linear_key_head_dim"]
        self.dv = cfg["linear_value_head_dim"]
        self.kd = self.Hk * self.dk
        self.vd = self.Hv * self.dv
        self.cdim = 2 * self.kd + self.vd
        self.in_proj_qkv = nn.Linear(self.H, self.cdim, bias=False)
        self.in_proj_z = nn.Linear(self.H, self.vd, bias=False)
        self.in_proj_a = nn.Linear(self.H, self.Hv, bias=False)
        self.in_proj_b = nn.Linear(self.H, self.Hv, bias=False)
        self.conv1d = nn.Conv1d(self.cdim, self.cdim, kernel_size=cfg["linear_conv_kernel_dim"], groups=self.cdim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.Hv))
        self.dt_bias = nn.Parameter(torch.zeros(self.Hv))
        self.norm = RefRMSNormGated(self.dv, eps=cfg["rms_norm_eps"], activation=cfg["output_gate_type"])
        self.out_proj = nn.Linear(self.vd, self.H, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, sl, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        qkv = F.silu(self.conv1d(F.pad(qkv, (3, 0)))).transpose(1, 2)
        z = self.in_proj_z(x).view(bs, sl, self.Hv, self.dv)
        a = self.in_proj_a(x).float()
        b = self.in_proj_b(x).float()
        q, k, v = torch.split(qkv, [self.kd, self.kd, self.vd], dim=-1)
        q = q.view(bs, sl, self.Hk, self.dk).float()
        k = k.view(bs, sl, self.Hk, self.dk).float()
        v = v.view(bs, sl, self.Hv, self.dv).float()
        rep = self.Hv // self.Hk
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (self.dk ** -0.5)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        state = torch.zeros(bs, self.Hv, self.dk, self.dv, device=x.device, dtype=torch.float32)
        outs = []
        for t in range(sl):
            al = g[:, t].exp().view(bs, self.Hv, 1, 1)
            state = state * al
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            pred = (state * kt.unsqueeze(-1)).sum(dim=-2)
            dl = (vt - pred) * beta[:, t].unsqueeze(-1)
            state = state + kt.unsqueeze(-1) * dl.unsqueeze(-2)
            outs.append((state * qt.unsqueeze(-1)).sum(dim=-2))
        core = torch.stack(outs, dim=1)
        core = self.norm(core.reshape(-1, self.dv), z.reshape(-1, self.dv)).view(bs, sl, self.vd)
        return self.out_proj(core.type_as(x))

class RefQSAIndexer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.n_heads = cfg["indexer_n_heads"]
        self.kv_heads = cfg["indexer_kv_heads"]
        self.head_dim = cfg["indexer_head_dim"]
        self.budget = cfg["indexer_budget"]
        self.comp_ratio = cfg["indexer_compress_ratio"]
        self.index_qk_proj = nn.Linear(cfg["hidden_size"], (self.n_heads + self.kv_heads) * self.head_dim, bias=False)
        self.q_layernorm = RefRMSNorm(self.head_dim, eps=cfg["rms_norm_eps"])
        self.k_layernorm = RefRMSNorm(self.head_dim, eps=cfg["rms_norm_eps"])
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bs, sl, _ = x.shape
        qk = self.index_qk_proj(x)
        q, k = torch.split(qk, [self.n_heads * self.head_dim, self.kv_heads * self.head_dim], dim=-1)
        q = self.q_layernorm(q.view(bs, sl, self.n_heads, self.head_dim))
        q = apply_rope_partial(q, cos.unsqueeze(2), sin.unsqueeze(2))
        k = k.view(bs, sl, self.head_dim)
        cg = sl // self.comp_ratio
        mask = torch.zeros(bs, sl, sl, dtype=torch.bool, device=x.device)
        gb = self.budget // self.comp_ratio
        if cg > 0:
            k_grp = k[:, : cg * self.comp_ratio].view(bs, cg, self.comp_ratio, self.head_dim).float().mean(dim=2).to(k.dtype)
            k_grp = self.k_layernorm(k_grp)
            cos_g = cos[:, : cg * self.comp_ratio : self.comp_ratio]
            sin_g = sin[:, : cg * self.comp_ratio : self.comp_ratio]
            k_grp = apply_rope_partial(k_grp, cos_g, sin_g)
            scores = torch.einsum("bthd,bgd->bthg", q.float(), k_grp.float()).relu().sum(dim=2) / math.sqrt(self.head_dim)
        else: scores = None
        for t in range(sl):
            t_cg = (t + 1) // self.comp_ratio
            tail0 = t_cg * self.comp_ratio
            if t_cg <= gb: mask[:, t, : t + 1] = True
            else:
                sc_t = scores[0, t, :t_cg]
                _, top_g = torch.topk(sc_t, gb, dim=-1)
                for g_idx in top_g.tolist(): mask[:, t, g_idx * self.comp_ratio : (g_idx + 1) * self.comp_ratio] = True
                mask[:, t, tail0 : t + 1] = True
        return mask

class RefAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.Hq = cfg["num_attention_heads"]
        self.Hkv = cfg["num_key_value_heads"]
        self.D = cfg["head_dim"]
        self.rep = self.Hq // self.Hkv
        self.q_proj = nn.Linear(cfg["hidden_size"], self.Hq * self.D * 2, bias=False)
        self.k_proj = nn.Linear(cfg["hidden_size"], self.Hkv * self.D, bias=False)
        self.v_proj = nn.Linear(cfg["hidden_size"], self.Hkv * self.D, bias=False)
        self.o_proj = nn.Linear(self.Hq * self.D, cfg["hidden_size"], bias=False)
        self.q_norm = RefRMSNorm(self.D, eps=cfg["rms_norm_eps"])
        self.k_norm = RefRMSNorm(self.D, eps=cfg["rms_norm_eps"])
        self.indexer = RefQSAIndexer(cfg)
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bs, sl, _ = x.shape
        q_raw, gate = torch.chunk(self.q_proj(x).view(bs, sl, self.Hq, self.D * 2), 2, dim=-1)
        gate = gate.reshape(bs, sl, -1)
        q = apply_rope_partial(self.q_norm(q_raw).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        k = apply_rope_partial(self.k_norm(self.k_proj(x).view(bs, sl, self.Hkv, self.D)).transpose(1, 2), cos.unsqueeze(1), sin.unsqueeze(1))
        v = self.v_proj(x).view(bs, sl, self.Hkv, self.D).transpose(1, 2)
        k_rep = k.repeat_interleave(self.rep, dim=1)
        v_rep = v.repeat_interleave(self.rep, dim=1)
        mask = self.indexer(x, cos, sin)
        attn = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * (self.D ** -0.5)
        attn = attn.masked_fill(~mask.unsqueeze(1), float("-inf"))
        w = torch.softmax(attn, dim=-1)
        out = torch.matmul(w, v_rep.float()).transpose(1, 2).contiguous().view(bs, sl, -1).type_as(x)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)

class RefSparseMoe(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.E = cfg["num_experts"]
        self.top_k = cfg["num_experts_per_tok"]
        self.norm_topk_prob = cfg["norm_topk_prob"]
        H, I = cfg["hidden_size"], cfg["moe_intermediate_size"]
        Is = cfg["shared_expert_intermediate_size"]
        self.gate = nn.Linear(H, self.E, bias=False)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.empty(self.E, 2 * I, H))
        self.experts.down_proj = nn.Parameter(torch.empty(self.E, H, I))
        self.shared_expert = nn.Module()
        self.shared_expert.gate_proj = nn.Linear(H, Is, bias=False)
        self.shared_expert.up_proj = nn.Linear(H, Is, bias=False)
        self.shared_expert.down_proj = nn.Linear(Is, H, bias=False)
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, sl, H = x.shape
        xf = x.view(-1, H)
        sh = self.shared_expert.down_proj(F.silu(self.shared_expert.gate_proj(xf)) * self.shared_expert.up_proj(xf))
        sh = torch.sigmoid(self.shared_expert_gate(xf)) * sh
        probs = F.softmax(self.gate(xf).float(), dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob: top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(xf)
        for ti in range(xf.shape[0]):
            acc = torch.zeros(H, device=x.device, dtype=torch.float32)
            for k in range(self.top_k):
                e = int(top_i[ti, k].item())
                w = top_w[ti, k]
                gu = F.linear(xf[ti : ti + 1], self.experts.gate_up_proj[e])
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
                dn = F.linear(act, self.experts.down_proj[e]).squeeze(0)
                acc = acc + w * dn.float()
            out[ti] = acc.type_as(x)
        return (out + sh).view(bs, sl, H)

class RefDecoderLayer(nn.Module):
    def __init__(self, cfg: dict, lidx: int):
        super().__init__()
        self.layer_type = cfg["layer_types"][lidx]
        if self.layer_type == "linear_attention": self.linear_attn = RefGatedDeltaNet(cfg)
        else: self.self_attn = RefAttention(cfg)
        self.mlp = RefSparseMoe(cfg)
        ple_ids = cfg.get("ple_layer_ids") or []
        self.ple = RefPLELayer(cfg, ple_ids.index(lidx + 1)) if (lidx + 1) in ple_ids else None
        self.attn_hyper_connection = RefGatedResidual(cfg)
        self.mlp_hyper_connection = RefGatedResidual(cfg)
    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.ple is not None: h = h + self.ple(h, input_ids)
        xm, res, inj = self.attn_hyper_connection(h)
        y = self.linear_attn(xm) if self.layer_type == "linear_attention" else self.self_attn(xm, cos, sin)
        h = res + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        xm, res, inj = self.mlp_hyper_connection(h)
        y = self.mlp(xm)
        h = res + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return h

class RefQwen4Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        lm = self.model.language_model
        lm.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        lm.layers = nn.ModuleList([RefDecoderLayer(cfg, i) for i in range(cfg["num_hidden_layers"])])
        lm.hyper_connection_mixer = RefGatedResidual(cfg, use_combine=False)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        lm = self.model.language_model
        bs, sl = input_ids.shape
        x = lm.embed_tokens(input_ids)
        rot = int(self.cfg["head_dim"] * self.cfg["partial_rotary_factor"])
        inv = 1.0 / (self.cfg["rope_theta"] ** (torch.arange(0, rot, 2, device=x.device, dtype=torch.float32) / rot))
        pos = torch.arange(sl, device=x.device, dtype=torch.float32).unsqueeze(0)
        freqs = pos.unsqueeze(-1) * inv
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).type_as(x)
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).type_as(x)
        h = x.repeat(1, 1, self.cfg["hc_count"])
        for layer in lm.layers: h = layer(h, cos, sin, input_ids)
        xm = lm.hyper_connection_mixer(h)
        return self.lm_head(xm).float()

def init_synthetic_weights(m: nn.Module, seed: int = 42):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "A_log" in name: p.uniform_(-2.0, 0.5)
            elif "dt_bias" in name: p.uniform_(-0.2, 0.2)
            elif "linear_attn.norm.weight" in name: p.normal_(1.0, 0.05)
            elif "norm" in name: p.normal_(0.0, 0.05)
            elif "embed_tokens" in name: p.normal_(0.0, 0.5)
            elif "ngram_embedding" in name: p.normal_(0.0, 0.05)
            elif "lm_head" in name or "mlp.gate.weight" in name: p.normal_(0.0, 0.04)
            else: p.normal_(0.0, 0.025)

def export_hf_dir(model: RefQwen4Model, cfg: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    full_cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": cfg}
    (out_dir / "config.json").write_text(json.dumps(full_cfg, indent=2), encoding="utf-8")
    vocab = {f"tok_{i}": i for i in range(cfg["vocab_size"])}
    vocab["<|endoftext|>"] = cfg["eos_token_id"]
    (out_dir / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": []}), encoding="utf-8")
    sd = {k: (v.to(torch.float16) if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.safetensors"))

class Qwen4DLL:
    def __init__(self, ama_path: Path, ple_path: Path | None = None, kv_bits: int = 16):
        dll_path = BIN_DIR / "amaterasu_qwen4.dll"
        if hasattr(os, "add_dll_directory"): os.add_dll_directory(str(BIN_DIR))
        lib = load_qwen4_dll(str(dll_path))
        self.lib = lib
        ok = lib.qwen4_init(str(ama_path).encode("utf-8"), str(ple_path).encode("utf-8") if ple_path else None, int(kv_bits), 2048)
        assert ok == 1, f"qwen4_init failed for {ama_path}"
    def info(self) -> list[int]:
        arr = (ctypes.c_int32 * 12)()
        assert self.lib.qwen4_get_info(arr) == 1
        return [int(arr[i]) for i in range(12)]
    def reset(self):
        self.lib.qwen4_reset()
    def forward_logits(self, toks: list[int], logits_start: int = 0) -> np.ndarray:
        V = self.info()[2]
        n = len(toks)
        cnt = n - logits_start
        ids = np.ascontiguousarray(toks, dtype=np.int32)
        out = np.empty((cnt, V), dtype=np.float32)
        rc = self.lib.qwen4_forward_logits(
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            logits_start,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert rc == n, f"qwen4_forward_logits failed: rc={rc}"
        return out
    def close(self):
        self.lib.qwen4_shutdown()

def check_unit_rht():
    dev = "cuda"
    for bs in (512, 1024):
        Hm = make_rht_matrix(bs, dev)
        err = (Hm @ Hm.T - torch.eye(bs, device=dev)).abs().max().item()
        assert err < 1e-5, f"RHT-{bs} orthogonality error={err}"
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    w512 = torch.randn(32, 512, device=dev)
    dt, sh, db, sb = quant_rht_i4(w512, H512, H1024, dev)
    assert dt == 4 and sh == [32, 512] and len(db) == 32 * (512 // 2) and len(sb) == 32 * (512 // 64) * 2
    print(f"[UNIT 0] RHT-512 & RHT-1024 orthogonality + packing PASS")

def run_case(tag: str, qsa_budget: int, seq_toks: list[int], prefill_len: int, profile: str, ple_dtype: str = "fp16", kv_bits: int = 16, min_cos: float = 0.9995, min_mean_cos: float = 0.9999, require_all_top1: bool = True):
    cfg = {
        "hidden_size": 2048,
        "hc_count": 4,
        "hc_lowrank": 256,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "output_gate_type": "sigmoid",
        "num_experts": 16,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "norm_topk_prob": True,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2048,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 256,
        "make_ngram_vocab_size_divisible_by": 128,
        "seed": 1234,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": qsa_budget,
        "indexer_compress_ratio": 4,
        "vocab_size": 1024,
        "eos_token_id": 1023,
    }
    case_dir = TEST_DIR / tag
    hf_dir = case_dir / "hf"
    ama_path = case_dir / f"model-{profile}-{ple_dtype}.ama"
    ref = RefQwen4Model(cfg).cuda().half()
    init_synthetic_weights(ref, seed=42)
    ref.eval()
    export_hf_dir(ref, cfg, hf_dir)
    ref = ref.float()
    cmd = [
        sys.executable,
        "-B",
        str(QWEN4_DIR / "qwen4_portable.py"),
        "convert",
        "--model-dir",
        str(hf_dir),
        "--out",
        str(ama_path),
        "--profile",
        profile,
        "--ple-dtype",
        ple_dtype,
    ]
    subprocess.run(cmd, check=True)
    inp = torch.tensor([seq_toks], device="cuda", dtype=torch.long)
    ref_logits = ref(inp)[0].detach().cpu().numpy()
    dll = Qwen4DLL(ama_path, kv_bits=kv_bits)
    try:
        info = dll.info()
        assert info[8] == 1, f"[{tag}] Expected PLE loaded in Host-Pinned RAM!"
        dll.reset()
        pf_logits = dll.forward_logits(seq_toks[:prefill_len], logits_start=0)
        dec_list = [dll.forward_logits([seq_toks[i]], logits_start=0) for i in range(prefill_len, len(seq_toks))]
        ama_logits = np.concatenate([pf_logits] + dec_list, axis=0)
    finally:
        dll.close()
    assert np.all(np.isfinite(ama_logits)), f"[{tag}] NaN/Inf in logits!"
    ref_top1 = np.argmax(ref_logits, axis=-1)
    ama_top1 = np.argmax(ama_logits, axis=-1)
    top1_match = int((ref_top1 == ama_top1).sum())
    tot = len(seq_toks)
    cos_list = []
    for t in range(tot):
        a, b = ref_logits[t], ama_logits[t]
        cos_list.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
    min_c = min(cos_list)
    mean_c = sum(cos_list) / len(cos_list)
    max_diff = float(np.max(np.abs(ref_logits - ama_logits)))
    print(
        f"[{tag}] profile={profile} ple={ple_dtype} kv={kv_bits}b | Top1={top1_match}/{tot} | min_cos={min_c:.6f} mean_cos={mean_c:.6f} | max_diff={max_diff:.5f}"
    )
    if require_all_top1:
        assert top1_match == tot, f"[{tag}] Top-1 mismatch: {top1_match}/{tot} (ref={ref_top1.tolist()} vs ama={ama_top1.tolist()})"
    assert min_c >= min_cos, f"[{tag}] min_cos {min_c:.6f} < {min_cos}"
    assert mean_c >= min_mean_cos, f"[{tag}] mean_cos {mean_c:.6f} < {min_mean_cos}"

def main():
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    check_unit_rht()
    seq_1a = [12, 45, 7, 89, 1023, 33, 44, 55, 66, 77, 88, 99, 101, 202, 303, 404]
    run_case("1a_fp16_dense", qsa_budget=2048, seq_toks=seq_1a, prefill_len=11, profile="fp16", min_cos=0.9995, min_mean_cos=0.9999, require_all_top1=True)
    seq_1b = [(i * 29 + 5) % 1020 for i in range(40)]
    seq_1b[13] = 1023
    run_case("1b_fp16_sparse", qsa_budget=16, seq_toks=seq_1b, prefill_len=35, profile="fp16", min_cos=0.9995, min_mean_cos=0.9999, require_all_top1=True)
    run_case("2a_int4_ple16", qsa_budget=2048, seq_toks=seq_1a, prefill_len=11, profile="int4-safe", ple_dtype="fp16", kv_bits=16, min_cos=0.995, min_mean_cos=0.996, require_all_top1=False)
    run_case("2b_int4_ple8_tq4", qsa_budget=2048, seq_toks=seq_1a, prefill_len=11, profile="int4-safe", ple_dtype="fp8", kv_bits=4, min_cos=0.993, min_mean_cos=0.996, require_all_top1=False)
    print("\nALL QWEN4 PARITY TESTS PASSED!")
if __name__ == "__main__": main()
