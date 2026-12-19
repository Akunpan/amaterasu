# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, json, math, struct, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import rmsnorm_1pw as _rmsnorm_1pw, rms_norm as _rmsnorm_plain, apply_rope_partial as _apply_rope_partial, grouped_conv_step as _grouped_conv, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)

class Qwen4DmtpHarvester:
    def __init__(self, ama_path: Path, ple_path: Path | None, max_ctx: int = 2048):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; build qwen4 first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        ple_b = str(ple_path).encode("utf-8") if (ple_path and ple_path.exists()) else b""
        if not self.lib.qwen4_init_ex(str(ama_path).encode("utf-8"), ple_b, b"", 4, int(max_ctx)):
            raise RuntimeError(f"qwen4_init_ex failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.hc = int(info[4])
        self.aux_req = [1000, 1010, 1020, 1030, 1039]
        self.aux_arr = (ctypes.c_int32 * len(self.aux_req))(*self.aux_req)
    def harvest_seq(self, ids: list[int], prompt_len: int):
        L = len(ids)
        ids_np = np.asarray(ids, dtype=np.int32)
        aux_np = np.empty((L, 5, self.H), dtype=np.uint16)
        hl_np = np.empty((L, self.H), dtype=np.uint16)
        n_log = max(1, L - prompt_len)
        t16_i = np.empty((n_log, 16), dtype=np.int32)
        t16_v = np.empty((n_log, 16), dtype=np.float32)
        self.lib.qwen4_reset()
        rc1 = self.lib.qwen4_forward_aux_top16(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            prompt_len,
            self.aux_arr,
            len(self.aux_req),
            aux_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            t16_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t16_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc1 != L: raise RuntimeError(f"qwen4_forward_aux_top16 failed rc={rc1} vs L={L}")
        if not np.array_equal(aux_np[:, 4, :], hl_np):
            max_diff = float(np.max(np.abs(aux_np[:, 4, :].view(np.float16).astype(np.float32) - hl_np.view(np.float16).astype(np.float32))))
            raise AssertionError(f"post_next_hc_mix slot 1039 mismatch vs hlast: max_diff={max_diff}")
        h_stream_np = np.empty((L, self.hc * self.H), dtype=np.uint16)
        self.lib.qwen4_reset()
        rc2 = self.lib.qwen4_forward_hidden(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            h_stream_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc2 != L: raise RuntimeError(f"qwen4_forward_hidden failed rc={rc2} vs L={L}")
        return aux_np, h_stream_np, t16_i[:, 0]
    def close(self) -> None:
        try:
            self.lib.qwen4_shutdown()
        except Exception:
            pass

def run_harvest(args: argparse.Namespace) -> None:
    seed = torch.load(args.seed_cache, map_location="cpu", weights_only=False)
    seed_recs = seed["records"]
    harv = Qwen4DmtpHarvester(Path(args.ama), Path(args.ple) if args.ple else None, max_ctx=args.max_ctx)
    records = []
    t0 = time.perf_counter()
    try:
        for idx, rec in enumerate(seed_recs, 1):
            ids = rec["ids"].tolist()
            p_len = int(rec["prompt_len"])
            dom = str(rec["domain"])
            aux_np, h_stream_np, top1_np = harv.harvest_seq(ids, p_len)
            records.append({
                "domain": dom,
                "prompt_len": p_len,
                "ids": rec["ids"].to(torch.int32).clone(),
                "aux": torch.from_numpy(aux_np.view(np.float16).copy()),
                "h_stream": torch.from_numpy(h_stream_np.view(np.float16).copy()),
                "dll_top1": torch.from_numpy(top1_np.copy()),
            })
            print(f"  [HARVEST {idx:2d}/{len(seed_recs)}] dom={dom:<4} L={len(ids):3d} p={p_len:3d} 1039==hlast PASS", flush=True)
    finally:
        harv.close()
    samp = records[0]["aux"].float()
    rms = [round(float(samp[:, i, :].pow(2).mean().sqrt()), 4) for i in range(5)]
    h_rms = round(float(records[0]["h_stream"].float().pow(2).mean().sqrt()), 4)
    print(f"[AUX SANITY] layers=[0,10,20,30,39] (post_next_hc_mix) rms={rms} | h_stream_rms={h_rms}", flush=True)
    out_path = Path(args.cache)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"aux_layers": [0, 10, 20, 30, 39], "feature_source": "post_next_hc_mix", "records": records}, out_path)
    print(f"[HARVEST DONE] {len(records)} seqs saved -> {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)

def load_amamtp_state(path: Path, dev: str) -> dict[str, torch.Tensor]:
    from convert_qwen4_dflash2 import dequant_rht_i4
    from qwen4_portable import make_rht_matrix
    hfmt = "<8s10I5Q5I2f18IQ"
    rfmt = "<96sII4Q6Q"
    hsz = struct.calcsize(hfmt)
    rsz = struct.calcsize(rfmt)
    raw = path.read_bytes()
    hdr_vals = list(struct.unpack(hfmt, raw[:hsz]))
    n_tensors = int(hdr_vals[10])
    p_off = int(hdr_vals[14])
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    out: dict[str, torch.Tensor] = {}
    for i in range(n_tensors):
        off = hsz + i * rsz
        r = struct.unpack(rfmt, raw[off : off + rsz])
        name = r[0].split(b"\x00", 1)[0].decode("utf-8")
        dt = int(r[1])
        ndim = int(r[2])
        shape = [int(x) for x in r[3 : 3 + ndim]]
        d_off, d_len = int(r[7]), int(r[8])
        s_off, s_len = int(r[9]), int(r[10])
        db = raw[p_off + d_off : p_off + d_off + d_len]
        sb = raw[p_off + s_off : p_off + s_off + s_len] if s_len > 0 else b""
        if dt == 0:
            t = torch.from_numpy(np.frombuffer(db, dtype=np.float16).copy()).to(dev, dtype=torch.float32).reshape(shape)
        elif dt == 1:
            nr = math.prod(shape[:-1]) if len(shape) > 1 else 1
            k = shape[-1]
            q8 = torch.from_numpy(np.frombuffer(db, dtype=np.uint8).copy()).view(torch.float8_e4m3fn).to(dev, dtype=torch.float32).reshape(nr, k)
            sc = torch.from_numpy(np.frombuffer(sb, dtype=np.float16).copy()).to(dev, dtype=torch.float32).reshape(nr, 1)
            t = (q8 * sc).reshape(shape)
        elif dt == 4: t = dequant_rht_i4(db, sb, shape, H512, H1024, dev)
        else: raise ValueError(f"Unsupported .amamtp dtype={dt} for {name}")
        out[name] = t
    return out

class Mtp1LRef(nn.Module):
    def __init__(self, st: dict[str, torch.Tensor], dev: str):
        super().__init__()
        self.dev = dev
        self.H = 2048
        self.hc = 4
        self.Hq = 16
        self.Hkv = 2
        self.D = 256
        self.rot = 64
        self.top_k = 8
        self.rope_theta = 10000000.0
        self.eps = 1e-6
        def t_f(k: str) -> torch.Tensor:
            return st[k].to(dev, dtype=torch.float32)
        p = "mtp.layers.0"
        self.pre_norm_h = t_f("mtp.pre_fc_norm_hidden.weight")
        self.pre_norm_e = t_f("mtp.pre_fc_norm_embedding.weight")
        self.fc_embedding = t_f("mtp.fc_embedding.weight")
        self.fc_hidden = t_f("mtp.fc_hidden.weight")
        self.attn_hc_norm = t_f(f"{p}.attn_hyper_connection.hc_norm.weight")
        self.attn_hc_dn = t_f(f"{p}.attn_hyper_connection.input_mix_weight_down.weight")
        self.attn_hc_up = t_f(f"{p}.attn_hyper_connection.input_mix_weight_up.weight")
        self.attn_hc_inj = t_f(f"{p}.attn_hyper_connection.block_inject_weight.weight")
        if f"{p}.self_attn.qkv_proj.weight" in st: self.qkv_proj = t_f(f"{p}.self_attn.qkv_proj.weight")
        else:
            self.qkv_proj = torch.cat([
                t_f(f"{p}.self_attn.q_proj.weight"),
                t_f(f"{p}.self_attn.k_proj.weight"),
                t_f(f"{p}.self_attn.v_proj.weight"),
            ], dim=0)
        self.o_proj = t_f(f"{p}.self_attn.o_proj.weight")
        self.q_norm = t_f(f"{p}.self_attn.q_norm.weight")
        self.k_norm = t_f(f"{p}.self_attn.k_norm.weight")
        self.mlp_hc_norm = t_f(f"{p}.mlp_hyper_connection.hc_norm.weight")
        self.mlp_hc_dn = t_f(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight")
        self.mlp_hc_up = t_f(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight")
        self.mlp_hc_inj = t_f(f"{p}.mlp_hyper_connection.block_inject_weight.weight")
        self.sh_gate = t_f(f"{p}.mlp.shared_expert.gate_proj.weight")
        self.sh_up = t_f(f"{p}.mlp.shared_expert.up_proj.weight")
        self.sh_dn = t_f(f"{p}.mlp.shared_expert.down_proj.weight")
        self.sh_sg_w = t_f(f"{p}.mlp.shared_expert_gate.weight")
        self.router_w = t_f(f"{p}.mlp.gate.weight")
        self.experts_gu = st[f"{p}.mlp.experts.gate_up_proj"].to(dev, dtype=torch.bfloat16)
        self.experts_dn = st[f"{p}.mlp.experts.down_proj"].to(dev, dtype=torch.bfloat16)
        self.mix_hc_norm = t_f("mtp.hyper_connection_mixer.hc_norm.weight")
        self.mix_hc_dn = t_f("mtp.hyper_connection_mixer.input_mix_weight_down.weight")
        self.mix_hc_up = t_f("mtp.hyper_connection_mixer.input_mix_weight_up.weight")
    def _gr(self, h_s: torch.Tensor, norm_w: torch.Tensor, dn_w: torch.Tensor, up_w: torch.Tensor, inj_w: torch.Tensor | None):
        hn = _rmsnorm_1pw(h_s, norm_w.view(self.hc, self.H), self.eps).view(-1, self.hc * self.H)
        wd = F.silu(F.linear(hn, dn_w) / float(self.hc))
        wu = torch.sigmoid(F.linear(wd, up_w)).view(-1, self.hc, self.H)
        mixed = (wu * hn.view(-1, self.hc, self.H)).mean(dim=1)
        if inj_w is None: return mixed, None
        inj = 2.0 * torch.sigmoid(F.linear(hn, inj_w) / float(self.hc))
        return mixed, inj
    @torch.no_grad()
    def forward_full(self, h_in_stream: torch.Tensor, tok_ids: torch.Tensor, embed_w: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        S = tok_ids.shape[0]
        hn_full = _rmsnorm_1pw(h_in_stream.float(), self.pre_norm_h, self.eps).view(S, self.hc, self.H)
        en = _rmsnorm_1pw(embed_w[tok_ids].float(), self.pre_norm_e, self.eps)
        fc_e = F.linear(en, self.fc_embedding)
        fc_h = F.linear(hn_full, self.fc_hidden)
        h_cur = fc_h + fc_e.unsqueeze(1)
        xm, inj_a = self._gr(h_cur, self.attn_hc_norm, self.attn_hc_dn, self.attn_hc_up, self.attn_hc_inj)
        qkv = F.linear(xm, self.qkv_proj)
        q_end = self.Hq * self.D * 2
        k_end = q_end + self.Hkv * self.D
        q_raw, gate = qkv[:, :q_end].view(S, self.Hq, 2 * self.D).chunk(2, dim=-1)
        k_raw = qkv[:, q_end:k_end].view(S, self.Hkv, self.D)
        v_cur = qkv[:, k_end:].view(S, self.Hkv, self.D).transpose(0, 1)
        q_cur = _apply_rope_partial(_rmsnorm_1pw(q_raw, self.q_norm, self.eps), pos_ids, self.rot, self.rope_theta).transpose(0, 1)
        k_cur = _apply_rope_partial(_rmsnorm_1pw(k_raw, self.k_norm, self.eps), pos_ids, self.rot, self.rope_theta).transpose(0, 1)
        rep = self.Hq // self.Hkv
        kr = k_cur.repeat_interleave(rep, dim=0)
        vr = v_cur.repeat_interleave(rep, dim=0)
        scores = torch.matmul(q_cur, kr.transpose(-2, -1)) * (self.D ** -0.5)
        cmask = torch.tril(torch.ones((S, S), device=q_cur.device, dtype=torch.bool))
        scores = scores.masked_fill(~cmask.unsqueeze(0), float("-inf"))
        aw = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(aw, vr).transpose(0, 1).contiguous().view(S, self.Hq * self.D)
        attn_out = attn_out * torch.sigmoid(gate.reshape(S, self.Hq * self.D))
        o_out = F.linear(attn_out, self.o_proj)
        h_mid = h_cur + o_out.unsqueeze(1) * inj_a.unsqueeze(-1)
        xm2, inj_m = self._gr(h_mid, self.mlp_hc_norm, self.mlp_hc_dn, self.mlp_hc_up, self.mlp_hc_inj)
        sh = F.linear(F.silu(F.linear(xm2, self.sh_gate)) * F.linear(xm2, self.sh_up), self.sh_dn)
        sh = torch.sigmoid(F.linear(xm2, self.sh_sg_w)) * sh
        r_probs = F.softmax(F.linear(xm2, self.router_w), dim=-1)
        top_w, top_i = torch.topk(r_probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        xm2_bf = xm2.to(torch.bfloat16)
        flat_i = top_i.reshape(-1)
        flat_w = top_w.reshape(-1)
        groups: dict[int, list[int]] = {}
        for p_idx, e_id in enumerate(flat_i.tolist()): groups.setdefault(e_id, []).append(p_idx)
        moe_out = torch.zeros((S, self.H), device=xm2.device, dtype=torch.float32)
        for e_id, idxs in groups.items():
            idx_t = torch.tensor(idxs, device=xm2.device, dtype=torch.long)
            tok_t = idx_t // self.top_k
            gu = F.linear(xm2_bf[tok_t], self.experts_gu[e_id])
            g, u = gu.chunk(2, dim=-1)
            dn = F.linear(F.silu(g) * u, self.experts_dn[e_id]).float()
            moe_out.index_add_(0, tok_t, dn * flat_w[idx_t].unsqueeze(-1))
        h_out = h_mid + (moe_out + sh).unsqueeze(1) * inj_m.unsqueeze(-1)
        x_out, _ = self._gr(h_out, self.mix_hc_norm, self.mix_hc_dn, self.mix_hc_up, None)
        return x_out

class DMTPReference(nn.Module):
    def __init__(self, cfg: dict, sd: dict[str, torch.Tensor], dev: torch.device):
        super().__init__()
        dc = cfg["dflash_config"]
        self.H = int(cfg["hidden_size"])
        self.I = int(cfg["intermediate_size"])
        self.L = int(cfg["num_hidden_layers"])
        self.Hq = int(cfg["num_attention_heads"])
        self.Hkv = int(cfg["num_key_value_heads"])
        self.D = int(cfg["head_dim"])
        self.hc = int(dc.get("hc_count", 4))
        self.rot = int(round(self.D * float(cfg.get("partial_rotary_factor", 0.25))))
        self.rope_theta = float(cfg.get("rope_theta", 10000000.0))
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.block_size = int(dc["block_size"])
        self.swa = int(dc.get("swa_window_size", 2048))
        self.layer_types = list(cfg["layer_types"])
        self.taps = int(dc["conv_kernel_size"])
        self.group_size = int(dc["conv_group_size"])
        self.ng = self.H // self.group_size
        self.mask_token_id = int(dc["mask_token_id"])
        self.top_k = int(dc["selector_top_k"])
        self.clip_mlp = float(dc.get("clip_mlp_output") or 0.0)
        self.cond_eps = float(dc.get("mtp_t1_residual_eps", 1e-6))
        self.sd = {k: v.to(dev) for k, v in sd.items()}
        self.dtype = next(iter(self.sd.values())).dtype
    def _hc_mix(self, h_s: torch.Tensor, pfx: str, with_combine: bool):
        w = self.sd
        S = h_s.shape[0]
        hn = _rmsnorm_1pw(h_s, w[f"{pfx}.hc_norm.weight"].view(self.hc, self.H), self.eps).view(S, self.hc * self.H)
        wd = F.silu(F.linear(hn, w[f"{pfx}.input_mix_weight_down.weight"]) / float(self.hc))
        wu = torch.sigmoid(F.linear(wd, w[f"{pfx}.input_mix_weight_up.weight"])).view(S, self.hc, self.H)
        mixed = (wu * hn.view(S, self.hc, self.H)).mean(dim=1)
        if not with_combine: return mixed, None
        inj = 2.0 * torch.sigmoid(F.linear(hn, w[f"{pfx}.block_inject_weight.weight"]) / float(self.hc))
        return mixed, inj
    @torch.no_grad()
    def project_context(self, aux_flat: torch.Tensor):
        w = self.sd
        ctx = _rmsnorm_1pw(F.linear(aux_flat.to(self.dtype), w["fc.weight"]), w["hidden_norm.weight"], self.eps)
        pos_ctx = torch.arange(ctx.shape[0], device=ctx.device, dtype=torch.long)
        kv_layers = []
        for l in range(self.L):
            p = f"layers.{l}.self_attn"
            k = F.linear(ctx, w[f"{p}.k_proj.weight"]).view(-1, self.Hkv, self.D)
            k = _apply_rope_partial(_rmsnorm_1pw(k, w[f"{p}.k_norm.weight"], self.eps), pos_ctx, self.rot, self.rope_theta)
            v = F.linear(ctx, w[f"{p}.v_proj.weight"]).view(-1, self.Hkv, self.D)
            kv_layers.append((k, v))
        return ctx, kv_layers
    @torch.no_grad()
    def condition_t1(self, blocks: torch.Tensor, h_mtp: torch.Tensor) -> torch.Tensor:
        w = self.sd
        hn = _rmsnorm_plain(h_mtp.to(self.dtype), w["mtp_prefix_conditioner.norm.weight"], self.cond_eps)
        delta = F.linear(F.linear(hn, w["mtp_prefix_conditioner.down_proj.weight"]), w["mtp_prefix_conditioner.proj.weight"])
        out = blocks.clone()
        out[1] = out[1] + delta
        return out
    @torch.no_grad()
    def forward_block(
        self,
        block_embeds: torch.Tensor,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        ctx_len: int,
        pos_blk: torch.Tensor,
        block_causal: bool = False,
    ) -> torch.Tensor:
        w = self.sd
        b_len = block_embeds.shape[0]
        h = block_embeds.to(self.dtype).unsqueeze(1).expand(b_len, self.hc, self.H).contiguous()
        rep = self.Hq // self.Hkv
        scale = 1.0 / math.sqrt(self.D)
        blk_mask = (
            torch.tril(torch.ones((b_len, b_len), device=h.device, dtype=torch.bool))
            if block_causal
            else torch.ones((b_len, b_len), device=h.device, dtype=torch.bool)
        )
        for l in range(self.L):
            lp = f"layers.{l}"
            is_swa = self.layer_types[l] == "sliding_attention"
            ctx_start = max(0, ctx_len - self.swa) if is_swa else 0
            c_len = ctx_len - ctx_start
            mixed, inj_a = self._hc_mix(h, f"{lp}.attn_hc", True)
            ac_d = F.linear(mixed, w[f"{lp}.attention_conv.kernel_projection.weight"]).view(b_len, 2, self.taps, self.ng)
            mixed_c = _grouped_conv(mixed, w[f"{lp}.attention_conv.base_kernel"][0], ac_d[:, 0], self.block_size, self.group_size, self.taps)
            q = F.linear(mixed_c, w[f"{lp}.self_attn.q_proj.weight"]).view(b_len, self.Hq, self.D)
            k = F.linear(mixed_c, w[f"{lp}.self_attn.k_proj.weight"]).view(b_len, self.Hkv, self.D)
            v = F.linear(mixed_c, w[f"{lp}.self_attn.v_proj.weight"]).view(b_len, self.Hkv, self.D)
            q = _apply_rope_partial(_rmsnorm_1pw(q, w[f"{lp}.self_attn.q_norm.weight"], self.eps), pos_blk, self.rot, self.rope_theta)
            k = _apply_rope_partial(_rmsnorm_1pw(k, w[f"{lp}.self_attn.k_norm.weight"], self.eps), pos_blk, self.rot, self.rope_theta)
            k_ctx_l, v_ctx_l = ctx_kv[l]
            k_all = torch.cat((k_ctx_l[ctx_start:ctx_len], k), dim=0).repeat_interleave(rep, dim=1)
            v_all = torch.cat((v_ctx_l[ctx_start:ctx_len], v), dim=0).repeat_interleave(rep, dim=1)
            valid = torch.cat((torch.ones((b_len, c_len), device=h.device, dtype=torch.bool), blk_mask), dim=1)
            scores = torch.bmm(q.transpose(0, 1).float(), k_all.permute(1, 2, 0).float()) * scale
            scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(self.dtype)
            attn_out = torch.bmm(probs, v_all.transpose(0, 1)).transpose(0, 1).reshape(b_len, self.Hq * self.D)
            gate = torch.sigmoid(F.linear(mixed_c, w[f"{lp}.self_attn.output_gate_proj.weight"]))
            attn_out = attn_out * gate
            attn_out = F.linear(attn_out, w[f"{lp}.self_attn.o_proj.weight"])
            attn_out = _grouped_conv(attn_out, w[f"{lp}.attention_conv.base_kernel"][1], ac_d[:, 1], self.block_size, self.group_size, self.taps)
            h = h + attn_out.unsqueeze(1) * inj_a.unsqueeze(-1)
            mixed_m, inj_m = self._hc_mix(h, f"{lp}.mlp_hc", True)
            mc_d = F.linear(mixed_m, w[f"{lp}.mlp_conv.kernel_projection.weight"]).view(b_len, 2, self.taps, self.ng)
            mixed_mc = _grouped_conv(mixed_m, w[f"{lp}.mlp_conv.base_kernel"][0], mc_d[:, 0], self.block_size, self.group_size, self.taps)
            mlp_out = F.linear(
                F.silu(F.linear(mixed_mc, w[f"{lp}.mlp.gate_proj.weight"])) * F.linear(mixed_mc, w[f"{lp}.mlp.up_proj.weight"]),
                w[f"{lp}.mlp.down_proj.weight"],
            )
            mlp_out = _grouped_conv(mlp_out, w[f"{lp}.mlp_conv.base_kernel"][1], mc_d[:, 1], self.block_size, self.group_size, self.taps)
            if self.clip_mlp > 0.0: mlp_out = mlp_out.clamp(-self.clip_mlp, self.clip_mlp)
            h = h + mlp_out.unsqueeze(1) * inj_m.unsqueeze(-1)
        out, _ = self._hc_mix(h, "hc_mixer", False)
        return out
    @torch.no_grad()
    def select_tail_greedy(self, h_slots: torch.Tensor, lm_head_w: torch.Tensor, t1_tok: int) -> tuple[list[int], list[int], list[float]]:
        w = self.sd
        logits = F.linear(h_slots.to(lm_head_w.dtype), lm_head_w).float()
        vals, cand_ids = torch.topk(logits, self.top_k, dim=-1)
        base_6 = cand_ids[:, 0].tolist()
        h_proj = F.linear(h_slots, w["candidate_selector.hidden_projection.weight"])
        pred_ids = torch.cat((torch.full((1, self.top_k), int(t1_tok), device=cand_ids.device, dtype=torch.long), cand_ids[:-1]), dim=0)
        preds = w["candidate_selector.predecessor_codebook"][pred_ids]
        keys = w["candidate_selector.successor_codebook"][cand_ids]
        edge = torch.einsum("lpr,lcr->lpc", preds * h_proj.unsqueeze(1), keys).float()
        scores = vals.unsqueeze(1) + edge
        row_idx = 0
        sel_6: list[int] = []
        p_top1_6: list[float] = []
        for e in range(h_slots.shape[0]):
            row = scores[e, row_idx]
            probs = torch.softmax(row, dim=-1)
            row_idx = int(row.argmax().item())
            sel_6.append(int(cand_ids[e, row_idx].item()))
            p_top1_6.append(float(probs[row_idx].item()))
        return base_6, sel_6, p_top1_6

def _walk_dmtp_sequence(
    step_cache: dict[int, tuple[int, list[int], list[int], list[float]]],
    dmtp: DMTPReference,
    t1_preds: list[int],
    h_mtps: torch.Tensor,
    ids: torch.Tensor,
    kv_layers,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    p_len: int,
    mode: str,
    p_min: float | None = None,
    block_causal: bool = False,
):
    dev = ids.device
    L = int(ids.shape[0])
    mask_id = dmtp.mask_token_id
    pos = p_len
    steps = toks = m_sum = 0
    hits = [0] * 7
    t1_cond = t2_cond = 0
    while pos < L - 1:
        cached = step_cache.get(pos)
        if cached is None:
            t1 = int(t1_preds[pos])
            blk_ids = torch.full((8,), mask_id, device=dev, dtype=torch.long)
            blk_ids[0] = ids[pos]
            blk_ids[1] = t1
            blk_emb = dmtp.condition_t1(embed_w[blk_ids], h_mtps[pos])
            pos_blk = torch.arange(pos, pos + 8, device=dev, dtype=torch.long)
            h_out = dmtp.forward_block(blk_emb, kv_layers, pos, pos_blk, block_causal=block_causal)
            b6, s6, p6 = dmtp.select_tail_greedy(h_out[1:7], lm_head_w, t1)
            cached = (t1, b6, s6, p6)
            step_cache[pos] = cached
        t1, b6, s6, p6 = cached
        draft_full = [t1] + (b6 if mode == "base" else s6)
        M_step = 8
        if p_min is not None:
            for e in range(2, 6):
                if p6[e] < p_min:
                    M_step = 2 + e
                    break
        draft = draft_full[: M_step - 1]
        rem = min(len(draft), L - 1 - pos)
        tgt = ids[pos + 1 : pos + 1 + rem].tolist()
        acc = 0
        for j in range(rem):
            if draft[j] == tgt[j]:
                acc += 1
                hits[j] += 1
            else: break
        if rem >= 2 and draft[0] == tgt[0]:
            t1_cond += 1
            if draft[1] == tgt[1]: t2_cond += 1
        steps += 1
        m_sum += M_step
        st = min(acc + 1, L - pos)
        toks += st
        pos += st
    return {"steps": steps, "toks": toks, "hits": hits, "m_sum": m_sum, "t1_cond": t1_cond, "t2_cond": t2_cond}

@torch.no_grad()
def run_eval(args: argparse.Namespace) -> None:
    from distill_qwen4_mtp import _load_hf_tensors
    from eval_qwen4_dflash2_gate import resolve_hf_dir
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    records = cache["records"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_dir = resolve_hf_dir(args.model_dir)
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    mtp_hf = Mtp1LRef(hf_t, str(dev))
    del hf_t
    opta_st = load_amamtp_state(Path(args.mtp), str(dev))
    mtp_opta = Mtp1LRef(opta_st, str(dev))
    del opta_st
    cfg = json.loads((Path(args.dmtp_dir) / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(Path(args.dmtp_dir) / "model.safetensors"))
    dmtp = DMTPReference(cfg, sd, dev)
    del sd
    torch.cuda.empty_cache()
    mtp_cache = {}
    for variant, m_mod in (("hf_mtp", mtp_hf), ("opta_mtp", mtp_opta)):
        per_seq = []
        tot_d1 = tot_n = 0
        by_dom_d1 = {}
        for rec in records:
            dom = rec["domain"]
            p_len = int(rec["prompt_len"])
            ids = rec["ids"].to(dev, dtype=torch.long)
            h_s = rec["h_stream"].to(dev)
            L = int(ids.shape[0])
            pos_ids = torch.arange(1, L, device=dev, dtype=torch.long)
            x1 = m_mod.forward_full(h_s[:-1], ids[1:], embed_w, pos_ids)
            t1_all = torch.argmax(F.linear(x1.to(lm_head_w.dtype), lm_head_w), dim=-1)
            h_by_pos = torch.zeros((L, dmtp.H), device=dev, dtype=x1.dtype)
            t_by_pos = [0] * L
            h_by_pos[1:] = x1
            for p in range(1, L): t_by_pos[p] = int(t1_all[p - 1].item())
            valid_n = max(0, (L - 1) - p_len)
            hits = int((t1_all[p_len - 1 : L - 2] == ids[p_len + 1 : L]).sum().item()) if valid_n > 0 else 0
            tot_d1 += hits
            tot_n += valid_n
            bd = by_dom_d1.setdefault(dom, [0, 0])
            bd[0] += hits
            bd[1] += valid_n
            per_seq.append((t_by_pos, h_by_pos))
        d1_pct = 100.0 * tot_d1 / max(1, tot_n)
        dom_s = " | ".join(f"{k}={100.0*v[0]/max(1,v[1]):.1f}%" for k, v in by_dom_d1.items())
        print(f"[GATE1 {variant:<8}] all-anchor d1={d1_pct:.2f}% ({tot_d1}/{tot_n}) | {dom_s}", flush=True)
        mtp_cache[variant] = (per_seq, d1_pct, by_dom_d1)
    if mtp_cache["opta_mtp"][1] < 70.0:
        raise RuntimeError(f"Gate 1 failed: Opt-A mtp1l d1={mtp_cache['opta_mtp'][1]:.2f}% < 70.0%")
    ctx_cache = []
    for rec in records:
        aux_flat = rec["aux"].to(dev).reshape(rec["ids"].shape[0], -1)
        _, kvl = dmtp.project_context(aux_flat)
        ctx_cache.append(kvl)
    code_idx = next((i for i, r in enumerate(records) if r["domain"] == "code"), 0)
    code_rec = records[code_idx]
    c_ids = code_rec["ids"].to(dev, dtype=torch.long)
    c_t1, c_hmtp = mtp_cache["opta_mtp"][0][code_idx]
    print(f"[GATE2 CODE ALIGNMENT] seq_idx={code_idx} L={c_ids.shape[0]} strict ctx_off=0:", flush=True)
    gate2_res = {}
    opta_step_caches: list[dict] = [{} for _ in records]
    for b_causal in (False, True):
        sc = opta_step_caches[code_idx] if not b_causal else {}
        sel = _walk_dmtp_sequence(
            sc, dmtp, c_t1, c_hmtp, c_ids, ctx_cache[code_idx],
            embed_w, lm_head_w, int(code_rec["prompt_len"]), mode="sel", block_causal=b_causal,
        )
        d1_c = 100.0 * sel["hits"][0] / max(1, sel["steps"])
        d2_cond = 100.0 * sel["t2_cond"] / max(1, sel["t1_cond"])
        al_c = sel["toks"] / max(1, sel["steps"])
        print(f"  block_causal={str(b_causal):<5} -> AL={al_c:.3f} d1={d1_c:.1f}% d2|T1_hit={d2_cond:.1f}%", flush=True)
        gate2_res[b_causal] = (al_c, d2_cond)
    if gate2_res[False][1] < 50.0: raise RuntimeError(f"Gate 2 failed: Code d2|T1_hit={gate2_res[False][1]:.1f}% < 50.0%")
    summary = {"gate1_d1": {k: round(v[1], 3) for k, v in mtp_cache.items()}, "variants": {}, "dynamic_trim": {}}
    results_by_var = {}
    for v_name in ("hf_mtp", "opta_mtp"):
        seq_preds = mtp_cache[v_name][0]
        step_caches = opta_step_caches if v_name == "opta_mtp" else [{} for _ in records]
        by_dom: dict[str, dict] = {}
        for idx, rec in enumerate(records):
            dom = rec["domain"]
            d = by_dom.setdefault(dom, {
                "seqs": 0, "mtp_steps": 0, "mtp_toks": 0, "mtp_hits": 0,
                "base_steps": 0, "base_toks": 0, "base_hits": [0] * 7,
                "sel_steps": 0, "sel_toks": 0, "sel_hits": [0] * 7,
                "sel_t1c": 0, "sel_t2c": 0,
            })
            d["seqs"] += 1
            ids = rec["ids"].to(dev, dtype=torch.long)
            p_len = int(rec["prompt_len"])
            t1_p, h_m = seq_preds[idx]
            pos = p_len
            L = int(ids.shape[0])
            while pos < L - 1:
                acc = 1 if t1_p[pos] == int(ids[pos + 1].item()) else 0
                d["mtp_hits"] += acc
                d["mtp_steps"] += 1
                st = min(acc + 1, L - pos)
                d["mtp_toks"] += st
                pos += st
            for mode in ("base", "sel"):
                r = _walk_dmtp_sequence(
                    step_caches[idx], dmtp, t1_p, h_m, ids, ctx_cache[idx],
                    embed_w, lm_head_w, p_len, mode=mode, block_causal=False,
                )
                d[f"{mode}_steps"] += r["steps"]
                d[f"{mode}_toks"] += r["toks"]
                for j in range(7): d[f"{mode}_hits"][j] += r["hits"][j]
                if mode == "sel":
                    d["sel_t1c"] += r["t1_cond"]
                    d["sel_t2c"] += r["t2_cond"]
        results_by_var[v_name] = by_dom
    print("\n=== DMTP OFFLINE GATE SUMMARY (STRICT ctx_off=0, block_causal=False) ===")
    for label, v_key, mode in (
        ("MTP-only (Opt-A, M=2)", "opta_mtp", "mtp"),
        ("HF raw MTP + Piggy12 (Base M=8)", "hf_mtp", "base"),
        ("HF raw MTP + Piggy12 (Sel  M=8)", "hf_mtp", "sel"),
        ("Opt-A mtp1l + Piggy12 (Base M=8)", "opta_mtp", "base"),
        ("Opt-A mtp1l + Piggy12 (Sel  M=8)", "opta_mtp", "sel"),
    ):
        by_dom = results_by_var[v_key]
        v_sum = {}
        print(f"\n[{label}]")
        tot_s = tot_t = 0
        tot_h = [0] * 7
        for dom in ("jp", "code", "math"):
            d = by_dom[dom]
            if mode == "mtp":
                al = d["mtp_toks"] / max(1, d["mtp_steps"])
                d1 = 100.0 * d["mtp_hits"] / max(1, d["mtp_steps"])
                tot_s += d["mtp_steps"]; tot_t += d["mtp_toks"]; tot_h[0] += d["mtp_hits"]
                print(f"  {dom:<4}: AL={al:.3f} (steps={d['mtp_steps']:4d}) | d1={d1:.1f}%")
                v_sum[dom] = {"AL": round(al, 3), "steps": d["mtp_steps"], "d1": round(d1, 1)}
            else:
                st = d[f"{mode}_steps"]
                al = d[f"{mode}_toks"] / max(1, st)
                pcts = [round(100.0 * d[f"{mode}_hits"][j] / max(1, st), 1) for j in range(7)]
                tot_s += st; tot_t += d[f"{mode}_toks"]
                for j in range(7): tot_h[j] += d[f"{mode}_hits"][j]
                cond_s = f" | d2|T1={100.0*d['sel_t2c']/max(1,d['sel_t1c']):.1f}%" if mode == "sel" else ""
                print(f"  {dom:<4}: AL={al:.3f} (steps={st:4d}) | d1..7={pcts}{cond_s}")
                v_sum[dom] = {"AL": round(al, 3), "steps": st, "slot_pct": pcts}
        o_al = tot_t / max(1, tot_s)
        o_p = [round(100.0 * tot_h[0] / max(1, tot_s), 1)] if mode == "mtp" else [round(100.0 * tot_h[j] / max(1, tot_s), 1) for j in range(7)]
        print(f"  ALL : AL={o_al:.3f} (steps={tot_s:4d}) | slot%={o_p}")
        v_sum["overall"] = {"AL": round(o_al, 3), "steps": tot_s, "slot_pct": o_p}
        summary["variants"][label] = v_sum
    print("\n=== DYNAMIC CONFIDENCE TRIM SIMULATION (Opt-A + Piggy12 Selector, M=4..8) ===")
    print("  Rough RTX 4090 Verify est: step_ms = 4.10 + 0.55*M (M=2->5.2ms, M=4->6.3ms, M=6->7.4ms, M=8->8.5ms)")
    opta_preds = mtp_cache["opta_mtp"][0]
    for p_min in (0.15, 0.25, 0.35, 0.45):
        trim_sum = {}
        all_s = all_t = all_m = 0
        dom_acc = {"jp": [0, 0, 0], "code": [0, 0, 0], "math": [0, 0, 0]}
        for idx, rec in enumerate(records):
            dom = rec["domain"]
            ids = rec["ids"].to(dev, dtype=torch.long)
            t1_p, h_m = opta_preds[idx]
            r = _walk_dmtp_sequence(
                opta_step_caches[idx], dmtp, t1_p, h_m, ids, ctx_cache[idx],
                embed_w, lm_head_w, int(rec["prompt_len"]), mode="sel", p_min=p_min, block_causal=False,
            )
            dom_acc[dom][0] += r["steps"]
            dom_acc[dom][1] += r["toks"]
            dom_acc[dom][2] += r["m_sum"]
        print(f"\n[p_min = {p_min:.2f}]")
        for dom in ("jp", "code", "math"):
            ds, dt, dm = dom_acc[dom]
            al = dt / max(1, ds)
            avg_m = dm / max(1, ds)
            est_tps = 1000.0 * al / (4.10 + 0.55 * avg_m)
            print(f"  {dom:<4}: AL={al:.3f} avg_M={avg_m:.2f} est={est_tps:5.1f} tok/s")
            trim_sum[dom] = {"AL": round(al, 3), "avg_M": round(avg_m, 2), "est_tps": round(est_tps, 1)}
            all_s += ds; all_t += dt; all_m += dm
        o_al = all_t / max(1, all_s)
        o_m = all_m / max(1, all_s)
        o_tps = 1000.0 * o_al / (4.10 + 0.55 * o_m)
        print(f"  ALL : AL={o_al:.3f} avg_M={o_m:.2f} est={o_tps:5.1f} tok/s")
        trim_sum["overall"] = {"AL": round(o_al, 3), "avg_M": round(o_m, 2), "est_tps": round(o_tps, 1)}
        summary["dynamic_trim"][f"{p_min:.2f}"] = trim_sum
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[REPORT SAVED] -> {rep_path}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("harvest", "eval"))
    ap.add_argument("--cache", default=str(USER_DATA_DIR / "dmtp_gate_cache.pt"))
    ap.add_argument("--seed-cache", default=str(USER_DATA_DIR / "dflash2_gate_cache.pt"))
    ap.add_argument("--dmtp-dir", default=str(MODELS_DIR / "qwen4-35b-a3b-dmtp"))
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--mtp", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32-mtp1l.amamtp"))
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--report", default=str(USER_DATA_DIR / "bench_reports" / "dmtp_gate_report.json"))
    args = ap.parse_args()
    if args.phase == "harvest": run_harvest(args)
    else: run_eval(args)
if __name__ == "__main__": main()
