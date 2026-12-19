# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, gc, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file, save_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import grouped_conv_batched, apply_rope_partial as apply_rope_partial_batched
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from eval_qwen4_dmtp_gate import (
    DMTPReference,
    Mtp1LRef,
    Qwen4DmtpHarvester,
    _apply_rope_partial,
    _rmsnorm_1pw,
    _rmsnorm_plain,
    _walk_dmtp_sequence,
    load_amamtp_state,
)

class FullDmtpHarvester(Qwen4DmtpHarvester):
    def harvest_full_seq(self, ids: list[int], tstart: int, verify_hlast: bool = False):
        L = len(ids)
        ids_np = np.asarray(ids, dtype=np.int32)
        aux_np = np.empty((L, 5, self.H), dtype=np.uint16)
        hl_np = np.empty((L, self.H), dtype=np.uint16)
        n_log = max(1, L - tstart)
        t16_i = np.empty((n_log, 16), dtype=np.int32)
        t16_v = np.empty((n_log, 16), dtype=np.float32)
        self.lib.qwen4_reset()
        rc1 = self.lib.qwen4_forward_aux_top16(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            tstart,
            self.aux_arr,
            len(self.aux_req),
            aux_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            t16_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t16_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc1 != L: raise RuntimeError(f"qwen4_forward_aux_top16 failed rc={rc1} vs L={L}")
        if verify_hlast and not np.array_equal(aux_np[:, 4, :], hl_np):
            diff = float(np.max(np.abs(aux_np[:, 4, :].view(np.float16).astype(np.float32) - hl_np.view(np.float16).astype(np.float32))))
            raise AssertionError(f"post_next_hc_mix slot 1039 mismatch vs hlast: max_diff={diff}")
        h_stream_np = np.empty((L, self.hc * self.H), dtype=np.uint16)
        self.lib.qwen4_reset()
        rc2 = self.lib.qwen4_forward_hidden(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            h_stream_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if rc2 != L: raise RuntimeError(f"qwen4_forward_hidden failed rc={rc2} vs L={L}")
        return aux_np, h_stream_np, t16_i, t16_v

@torch.no_grad()
def run_harvest(args: argparse.Namespace) -> None:
    from distill_qwen4_mtp import _load_hf_tensors
    from eval_qwen4_dflash2_gate import resolve_hf_dir
    seed_meta = torch.load(Path(args.seed_ft_meta), map_location="cpu", weights_only=False)
    seed_rows = seed_meta["rows"]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    aux_path = cache_dir / "aux.f16"
    hs_tmp_path = cache_dir / "h_stream.f16"
    mtp_h_path = cache_dir / "mtp_h.f16"
    t0 = time.perf_counter()
    harv = FullDmtpHarvester(Path(args.ama), Path(args.ple) if args.ple else None, max_ctx=args.max_ctx)
    rows = []
    off = 0
    tot_toks = 0
    try:
        with aux_path.open("wb") as fa, hs_tmp_path.open("wb") as fh:
            for idx, r in enumerate(seed_rows, 1):
                ids = r["ids"].tolist()
                L = len(ids)
                ts = int(r["tstart"])
                aux_np, h_stream_np, t16_i, t16_v = harv.harvest_full_seq(ids, ts, verify_hlast=(idx <= 5))
                fa.write(aux_np.astype(np.uint16, copy=False).tobytes())
                fh.write(h_stream_np.astype(np.uint16, copy=False).tobytes())
                rows.append({
                    "domain": str(r["domain"]),
                    "is_onp": bool(r["is_onp"]),
                    "ids": np.asarray(ids, dtype=np.int32),
                    "t16_i": t16_i.astype(np.int32, copy=False),
                    "t16_v": t16_v.astype(np.float16, copy=False),
                    "tstart": ts,
                    "offset": off,
                    "len": L,
                })
                off += L
                tot_toks += L
                if idx % 150 == 0 or idx == len(seed_rows):
                    print(f"  [PASS1 DLL HARVEST] {idx}/{len(seed_rows)} toks={tot_toks:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        harv.close()
        del harv
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    t1_time = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_dir = resolve_hf_dir(args.model_dir)
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    del hf_t
    opta_st = load_amamtp_state(Path(args.mtp), str(dev))
    mtp_opta = Mtp1LRef(opta_st, str(dev))
    del opta_st
    torch.cuda.empty_cache()
    hs_mm = np.memmap(hs_tmp_path, dtype=np.uint16, mode="r").reshape(-1, 4 * 2048)
    onp_hits = onp_tot = 0
    all_hits = all_tot = 0
    with mtp_h_path.open("wb") as fm:
        for idx, row in enumerate(rows, 1):
            L = int(row["len"])
            ts = int(row["tstart"])
            p_len = ts + 1
            ids_np = row["ids"]
            ids_t = torch.from_numpy(ids_np).to(dev, dtype=torch.long)
            hs_raw = np.frombuffer(hs_mm[row["offset"] : row["offset"] + L].tobytes(), dtype=np.float16)
            h_s = torch.from_numpy(hs_raw.copy()).to(dev).view(L, 4 * 2048)
            pos_ids = torch.arange(1, L, device=dev, dtype=torch.long)
            x1 = mtp_opta.forward_full(h_s[:-1], ids_t[1:], embed_w, pos_ids)
            t1_all = torch.argmax(F.linear(x1.to(lm_head_w.dtype), lm_head_w), dim=-1)
            h_mtp_full = torch.zeros((L, 2048), dtype=torch.float16, device=dev)
            h_mtp_full[1:] = x1.to(torch.float16)
            fm.write(h_mtp_full.cpu().numpy().view(np.uint16).tobytes())
            t1_pred_arr = np.zeros((L,), dtype=np.int32)
            t1_pred_arr[1:] = t1_all.cpu().numpy().astype(np.int32)
            row["t1_pred"] = t1_pred_arr
            valid_n = max(0, (L - 1) - p_len)
            hits = int((t1_all[p_len - 1 : L - 2] == ids_t[p_len + 1 : L]).sum().item()) if valid_n > 0 else 0
            row["t1_match_rate"] = round(hits / max(1, valid_n), 4)
            all_hits += hits
            all_tot += valid_n
            if row["is_onp"]:
                onp_hits += hits
                onp_tot += valid_n
            if idx % 200 == 0 or idx == len(rows):
                print(f"  [PASS2 MTP-1L] {idx}/{len(rows)} ({time.perf_counter()-t1_time:.1f}s)", flush=True)
    del hs_mm
    gc.collect()
    hs_tmp_path.unlink(missing_ok=True)
    del mtp_opta, embed_w, lm_head_w
    torch.cuda.empty_cache()
    onp_d1 = 100.0 * onp_hits / max(1, onp_tot)
    all_d1 = 100.0 * all_hits / max(1, all_tot)
    print(f"[PASS2 SANITY] Opt-A mtp1l d1: onp={onp_d1:.2f}% ({onp_hits}/{onp_tot}) | all={all_d1:.2f}% ({all_hits}/{all_tot})", flush=True)
    if onp_d1 < 70.0: raise RuntimeError(f"Opt-A mtp1l on-policy d1={onp_d1:.2f}% < 70.0%")
    torch.save({"H": 2048, "aux_layers": [0, 10, 20, 30, 39], "feature_source": "post_next_hc_mix", "rows": rows}, cache_dir / "meta.pt")
    print(f"[HARVEST DONE] {len(rows)} seqs ({tot_toks:,} toks) -> {cache_dir} (h_stream deleted) in {time.perf_counter()-t0:.1f}s", flush=True)
RHT_QAT_SUFS = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight", "output_gate_proj.weight",
    "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight", "fc.weight",
)

class TrainableDMTP(nn.Module):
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
        self.cond_eps = float(dc.get("mtp_t1_residual_eps", 1e-6))
        self.block_size = int(dc["block_size"])
        self.swa = int(dc.get("swa_window_size", 2048))
        self.layer_types = list(cfg["layer_types"])
        self.taps = int(dc["conv_kernel_size"])
        self.group_size = int(dc["conv_group_size"])
        self.ng = self.H // self.group_size
        self.mask_token_id = int(dc["mask_token_id"])
        self.top_k = int(dc["selector_top_k"])
        self.clip_mlp = float(dc.get("clip_mlp_output") or 0.0)
        self.cfg = cfg
        self.w = nn.ParameterDict()
        self.frozen = nn.ParameterDict()
        self.orig_names: dict[str, str] = {}
        self.safe_names: dict[str, str] = {}
        frozen_keys = {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
        for k, v in sd.items():
            sk = k.replace(".", "__")
            self.orig_names[sk] = k
            self.safe_names[k] = sk
            if k in frozen_keys: self.frozen[sk] = nn.Parameter(v.to(dev, dtype=torch.bfloat16), requires_grad=False)
            else: self.w[sk] = nn.Parameter(v.to(dev, dtype=torch.float32), requires_grad=True)
        from distill_qwen4_mtp import _rht_i4_ste, _rht_signs
        from qwen4_portable import make_rht_matrix
        h_mats = {512: make_rht_matrix(512, str(dev)), 1024: make_rht_matrix(1024, str(dev))}
        signs_by_k: dict[int, torch.Tensor] = {}
        self.qat_meta: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        self.qat_active: bool = False
        self._rht_i4_ste = _rht_i4_ste
        for orig_k, sk in self.safe_names.items():
            if sk not in self.w: continue
            p = self.w[sk]
            if p.ndim == 2 and (p.shape[1] % 512 == 0) and any(orig_k.endswith(sf) for sf in RHT_QAT_SUFS):
                k_dim = int(p.shape[1])
                blk = 1024 if (k_dim % 1024 == 0) else 512
                if k_dim not in signs_by_k: signs_by_k[k_dim] = _rht_signs(k_dim, str(dev))
                self.qat_meta[orig_k] = (blk, h_mats[blk], signs_by_k[k_dim])
    def _p(self, orig_k: str) -> torch.Tensor:
        sk = self.safe_names[orig_k]
        if self.qat_active and orig_k in self.qat_meta and sk in self.w:
            blk, h_mat, signs = self.qat_meta[orig_k]
            return self._rht_i4_ste(self.w[sk], h_mat, signs, blk)
        return self.w[sk] if sk in self.w else self.frozen[sk]
    def _hc_mix_batched(self, h_s: torch.Tensor, pfx: str, with_combine: bool):
        b_blk, b_len, hc, h_dim = h_s.shape
        hn = _rmsnorm_1pw(h_s, self._p(f"{pfx}.hc_norm.weight").view(hc, h_dim), self.eps).view(b_blk, b_len, hc * h_dim)
        wd = F.silu(F.linear(hn, self._p(f"{pfx}.input_mix_weight_down.weight")) / float(hc))
        wu = torch.sigmoid(F.linear(wd, self._p(f"{pfx}.input_mix_weight_up.weight"))).view(b_blk, b_len, hc, h_dim)
        mixed = (wu * hn.view(b_blk, b_len, hc, h_dim)).mean(dim=2)
        if not with_combine: return mixed, None
        inj = 2.0 * torch.sigmoid(F.linear(hn, self._p(f"{pfx}.block_inject_weight.weight")) / float(hc))
        return mixed, inj
    def project_context(self, aux_flat: torch.Tensor):
        ctx = _rmsnorm_1pw(F.linear(aux_flat, self._p("fc.weight")), self._p("hidden_norm.weight"), self.eps)
        pos_ctx = torch.arange(ctx.shape[0], device=ctx.device, dtype=torch.long)
        kv_layers = []
        for l in range(self.L):
            p = f"layers.{l}.self_attn"
            k = F.linear(ctx, self._p(f"{p}.k_proj.weight")).view(-1, self.Hkv, self.D)
            k = apply_rope_partial_batched(_rmsnorm_1pw(k, self._p(f"{p}.k_norm.weight"), self.eps), pos_ctx, self.rot, self.rope_theta)
            v = F.linear(ctx, self._p(f"{p}.v_proj.weight")).view(-1, self.Hkv, self.D)
            kv_layers.append((k, v))
        return kv_layers
    def condition_t1_batched(self, blk_embeds: torch.Tensor, h_mtp: torch.Tensor) -> torch.Tensor:
        hn = _rmsnorm_plain(h_mtp, self._p("mtp_prefix_conditioner.norm.weight"), self.cond_eps)
        delta = F.linear(F.linear(hn, self._p("mtp_prefix_conditioner.down_proj.weight")), self._p("mtp_prefix_conditioner.proj.weight"))
        zero_pad = torch.zeros_like(blk_embeds)
        out = blk_embeds + torch.cat((zero_pad[:, :1], delta.unsqueeze(1).to(blk_embeds.dtype), zero_pad[:, 2:]), dim=1)
        return out
    def forward_blocks(
        self,
        block_embeds: torch.Tensor,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        anchors: torch.Tensor,
        ctx_total_len: int,
    ) -> torch.Tensor:
        dev = block_embeds.device
        b_blk, b_len, _ = block_embeds.shape
        pos_blk = anchors.unsqueeze(1) + torch.arange(b_len, device=dev, dtype=torch.long).unsqueeze(0)
        pos_ctx = torch.arange(ctx_total_len, device=dev, dtype=torch.long)
        pk_ctx = pos_ctx.view(1, 1, -1)
        anc = anchors.view(b_blk, 1, 1)
        valid_full_ctx = pk_ctx < anc
        valid_swa_ctx = valid_full_ctx & ((anc - pk_ctx) <= self.swa)
        valid_blk = torch.ones((b_blk, b_len, b_len), device=dev, dtype=torch.bool)
        mask_full = torch.where(torch.cat((valid_full_ctx.expand(-1, b_len, -1), valid_blk), dim=-1), 0.0, -1e9).unsqueeze(1)
        mask_swa = torch.where(torch.cat((valid_swa_ctx.expand(-1, b_len, -1), valid_blk), dim=-1), 0.0, -1e9).unsqueeze(1)
        rep = self.Hq // self.Hkv
        scale = 1.0 / math.sqrt(self.D)
        h = block_embeds.unsqueeze(2).expand(b_blk, b_len, self.hc, self.H)
        for l in range(self.L):
            lp = f"layers.{l}"
            attn_mask = mask_swa if self.layer_types[l] == "sliding_attention" else mask_full
            mixed, inj_a = self._hc_mix_batched(h, f"{lp}.attn_hc", True)
            ac_d = F.linear(mixed, self._p(f"{lp}.attention_conv.kernel_projection.weight")).view(b_blk, b_len, 2, self.taps, self.ng)
            mixed_c = grouped_conv_batched(mixed, self._p(f"{lp}.attention_conv.base_kernel")[0], ac_d[:, :, 0], self.group_size)
            q = F.linear(mixed_c, self._p(f"{lp}.self_attn.q_proj.weight")).view(b_blk, b_len, self.Hq, self.D)
            k = F.linear(mixed_c, self._p(f"{lp}.self_attn.k_proj.weight")).view(b_blk, b_len, self.Hkv, self.D)
            v = F.linear(mixed_c, self._p(f"{lp}.self_attn.v_proj.weight")).view(b_blk, b_len, self.Hkv, self.D)
            q = apply_rope_partial_batched(_rmsnorm_1pw(q, self._p(f"{lp}.self_attn.q_norm.weight"), self.eps), pos_blk, self.rot, self.rope_theta)
            k = apply_rope_partial_batched(_rmsnorm_1pw(k, self._p(f"{lp}.self_attn.k_norm.weight"), self.eps), pos_blk, self.rot, self.rope_theta)
            k_ctx_l, v_ctx_l = ctx_kv[l]
            k_all = torch.cat((k_ctx_l[:ctx_total_len].unsqueeze(0).expand(b_blk, -1, -1, -1), k), dim=1).repeat_interleave(rep, dim=2)
            v_all = torch.cat((v_ctx_l[:ctx_total_len].unsqueeze(0).expand(b_blk, -1, -1, -1), v), dim=1).repeat_interleave(rep, dim=2)
            scores = torch.matmul(q.permute(0, 2, 1, 3).float(), k_all.permute(0, 2, 3, 1).float()) * scale + attn_mask
            probs = torch.softmax(scores, dim=-1).to(h.dtype)
            attn_out = torch.matmul(probs, v_all.permute(0, 2, 1, 3)).permute(0, 2, 1, 3).reshape(b_blk, b_len, self.Hq * self.D)
            gate = torch.sigmoid(F.linear(mixed_c, self._p(f"{lp}.self_attn.output_gate_proj.weight")))
            attn_out = F.linear(attn_out * gate, self._p(f"{lp}.self_attn.o_proj.weight"))
            attn_out = grouped_conv_batched(attn_out, self._p(f"{lp}.attention_conv.base_kernel")[1], ac_d[:, :, 1], self.group_size)
            h = h + attn_out.unsqueeze(2) * inj_a.unsqueeze(-1)
            mixed_m, inj_m = self._hc_mix_batched(h, f"{lp}.mlp_hc", True)
            mc_d = F.linear(mixed_m, self._p(f"{lp}.mlp_conv.kernel_projection.weight")).view(b_blk, b_len, 2, self.taps, self.ng)
            mixed_mc = grouped_conv_batched(mixed_m, self._p(f"{lp}.mlp_conv.base_kernel")[0], mc_d[:, :, 0], self.group_size)
            mlp_out = F.linear(
                F.silu(F.linear(mixed_mc, self._p(f"{lp}.mlp.gate_proj.weight"))) * F.linear(mixed_mc, self._p(f"{lp}.mlp.up_proj.weight")),
                self._p(f"{lp}.mlp.down_proj.weight"),
            )
            mlp_out = grouped_conv_batched(mlp_out, self._p(f"{lp}.mlp_conv.base_kernel")[1], mc_d[:, :, 1], self.group_size)
            if self.clip_mlp > 0.0: mlp_out = mlp_out.clamp(-self.clip_mlp, self.clip_mlp)
            h = h + mlp_out.unsqueeze(2) * inj_m.unsqueeze(-1)
        out, _ = self._hc_mix_batched(h, "hc_mixer", False)
        return out
    def export_state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        for sk, p in self.w.items(): out[self.orig_names[sk]] = p.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        for sk, p in self.frozen.items(): out[self.orig_names[sk]] = p.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        return out
    def build_ref_sd(self, dev: torch.device) -> dict[str, torch.Tensor]:
        out = {}
        for sk, p in self.w.items(): out[self.orig_names[sk]] = p.detach().to(device=dev, dtype=torch.bfloat16)
        for sk, p in self.frozen.items(): out[self.orig_names[sk]] = p.detach().to(device=dev, dtype=torch.bfloat16)
        return out

@torch.no_grad()
def eval_dmtp_gate(
    tag: str,
    model: TrainableDMTP,
    records: list[dict],
    gate_mtp_preds: list[tuple[list[int], torch.Tensor]],
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    dev: torch.device,
    run_trim: bool = False,
) -> dict:
    model.eval()
    dmtp_ref = DMTPReference(model.cfg, model.build_ref_sd(dev), dev)
    by_dom: dict[str, dict] = {}
    step_caches: list[dict] = [{} for _ in records]
    for idx, rec in enumerate(records):
        dom = rec["domain"]
        d = by_dom.setdefault(dom, {
            "seqs": 0,
            "base_steps": 0, "base_toks": 0, "base_hits": [0] * 7,
            "sel_steps": 0, "sel_toks": 0, "sel_hits": [0] * 7,
            "sel_t1c": 0, "sel_t2c": 0,
        })
        d["seqs"] += 1
        ids = rec["ids"].to(dev, dtype=torch.long)
        aux_flat = rec["aux"].to(dev).reshape(ids.shape[0], -1)
        _, kv_layers = dmtp_ref.project_context(aux_flat)
        t1_p, h_m = gate_mtp_preds[idx]
        p_len = int(rec["prompt_len"])
        for mode in ("base", "sel"):
            r = _walk_dmtp_sequence(
                step_caches[idx], dmtp_ref, t1_p, h_m, ids, kv_layers,
                embed_w, lm_head_w, p_len, mode=mode, block_causal=False,
            )
            d[f"{mode}_steps"] += r["steps"]
            d[f"{mode}_toks"] += r["toks"]
            for j in range(7): d[f"{mode}_hits"][j] += r["hits"][j]
            if mode == "sel":
                d["sel_t1c"] += r["t1_cond"]
                d["sel_t2c"] += r["t2_cond"]
    out: dict = {"domains": {}, "overall": {}}
    ab_s = ab_t = as_s = as_t = 0
    for dom in ("jp", "code", "math"):
        if dom not in by_dom: continue
        d = by_dom[dom]
        ab_s += d["base_steps"]; ab_t += d["base_toks"]
        as_s += d["sel_steps"]; as_t += d["sel_toks"]
        out["domains"][dom] = {
            "base_AL": round(d["base_toks"] / max(1, d["base_steps"]), 3),
            "sel_AL": round(d["sel_toks"] / max(1, d["sel_steps"]), 3),
            "d2_cond": round(100.0 * d["sel_t2c"] / max(1, d["sel_t1c"]), 1),
            "sel_slot_pct": [round(100.0 * d["sel_hits"][j] / max(1, d["sel_steps"]), 1) for j in range(7)],
        }
    out["overall"] = {"base_AL": round(ab_t / max(1, ab_s), 3), "sel_AL": round(as_t / max(1, as_s), 3)}
    jp, cd, mt = out["domains"]["jp"], out["domains"]["code"], out["domains"]["math"]
    print(
        f"  [{tag:<13}] JP={jp['base_AL']:.3f}/{jp['sel_AL']:.3f} (d2|T1={jp['d2_cond']:.1f}% {jp['sel_slot_pct'][:4]}) | "
        f"Code={cd['sel_AL']:.3f} (d2|T1={cd['d2_cond']:.1f}%) | "
        f"Math={mt['sel_AL']:.3f} | All={out['overall']['sel_AL']:.3f}",
        flush=True,
    )
    if run_trim:
        ctx_all = [dmtp_ref.project_context(rec["aux"].to(dev).reshape(rec["ids"].shape[0], -1))[1] for rec in records]
        out["dynamic_trim"] = {}
        print(f"\n=== DYNAMIC TRIM SIMULATION ({tag}, M=4..8) ===", flush=True)
        for p_min in (0.15, 0.25, 0.35, 0.45):
            dom_acc = {"jp": [0, 0, 0], "code": [0, 0, 0], "math": [0, 0, 0]}
            for idx, rec in enumerate(records):
                dom = rec["domain"]
                ids = rec["ids"].to(dev, dtype=torch.long)
                t1_p, h_m = gate_mtp_preds[idx]
                r = _walk_dmtp_sequence(
                    step_caches[idx], dmtp_ref, t1_p, h_m, ids, ctx_all[idx],
                    embed_w, lm_head_w, int(rec["prompt_len"]), mode="sel", p_min=p_min, block_causal=False,
                )
                dom_acc[dom][0] += r["steps"]
                dom_acc[dom][1] += r["toks"]
                dom_acc[dom][2] += r["m_sum"]
            t_sum = {}
            os = ot = om = 0
            for dom in ("jp", "code", "math"):
                ds, dt, dm = dom_acc[dom]
                al = dt / max(1, ds)
                am = dm / max(1, ds)
                tps = 1000.0 * al / (4.10 + 0.55 * am)
                t_sum[dom] = {"AL": round(al, 3), "avg_M": round(am, 2), "est_tps": round(tps, 1)}
                os += ds; ot += dt; om += dm
            o_al, o_m = ot / max(1, os), om / max(1, os)
            t_sum["overall"] = {"AL": round(o_al, 3), "avg_M": round(o_m, 2), "est_tps": round(1000.0 * o_al / (4.10 + 0.55 * o_m), 1)}
            out["dynamic_trim"][f"{p_min:.2f}"] = t_sum
            print(
                f"  p_min={p_min:.2f} -> JP {t_sum['jp']['AL']:.3f} (M={t_sum['jp']['avg_M']:.2f}, {t_sum['jp']['est_tps']} tok/s) | "
                f"Code {t_sum['code']['AL']:.3f} ({t_sum['code']['est_tps']} tok/s) | "
                f"Math {t_sum['math']['AL']:.3f} ({t_sum['math']['est_tps']} tok/s) | "
                f"All {t_sum['overall']['est_tps']} tok/s",
                flush=True,
            )
    return out

@torch.no_grad()
def apply_rht_int4_sim(model: TrainableDMTP, dev: torch.device) -> dict[str, torch.Tensor]:
    from convert_qwen4_dflash2 import dequant_rht_i4
    from qwen4_portable import make_rht_matrix, quant_rht_i4
    H512 = make_rht_matrix(512, str(dev))
    H1024 = make_rht_matrix(1024, str(dev))
    backups: dict[str, torch.Tensor] = {}
    q_cnt = 0
    for orig_k, sk in model.safe_names.items():
        if sk not in model.w: continue
        p = model.w[sk]
        if p.ndim == 2 and (p.shape[1] % 512 == 0) and any(orig_k.endswith(sf) for sf in RHT_QAT_SUFS):
            backups[sk] = p.detach().clone()
            dt, sh, db, sb = quant_rht_i4(p.detach().to(torch.bfloat16), H512, H1024, str(dev))
            assert dt == 4
            p.copy_(dequant_rht_i4(db, sb, sh, H512, H1024, str(dev)))
            q_cnt += 1
    print(f"[RHT-INT4 SIM] Quantized {q_cnt} linear matrices (RHT-1024/512 + INT4 g64)", flush=True)
    return backups

def run_train(args: argparse.Namespace) -> None:
    from distill_qwen4_mtp import _load_hf_tensors
    from eval_qwen4_dflash2_gate import resolve_hf_dir
    cache_dir = Path(args.cache_dir)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)
    rows = [r for r in meta["rows"] if r["len"] >= r["tstart"] + 12]
    aux_mm = np.memmap(cache_dir / "aux.f16", dtype=np.uint16, mode="r").reshape(-1, 5 * int(meta["H"]))
    mtp_h_mm = np.memmap(cache_dir / "mtp_h.f16", dtype=np.uint16, mode="r").reshape(-1, int(meta["H"]))
    gate_cache = torch.load(Path(args.gate_cache), map_location="cpu", weights_only=False)
    gate_records = gate_cache["records"]
    cfg = json.loads((Path(args.dmtp_dir) / "config.json").read_text(encoding="utf-8"))
    init_path = Path(args.init_sf) if args.init_sf else (Path(args.dmtp_dir) / "model.safetensors")
    sd = load_file(str(init_path))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_dir = resolve_hf_dir(args.model_dir)
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    del hf_t
    opta_st = load_amamtp_state(Path(args.mtp), str(dev))
    mtp_opta = Mtp1LRef(opta_st, str(dev))
    del opta_st
    gate_mtp_preds = []
    with torch.no_grad():
        for rec in gate_records:
            ids = rec["ids"].to(dev, dtype=torch.long)
            h_s = rec["h_stream"].to(dev)
            L = int(ids.shape[0])
            pos_ids = torch.arange(1, L, device=dev, dtype=torch.long)
            x1 = mtp_opta.forward_full(h_s[:-1], ids[1:], embed_w, pos_ids)
            t1_all = torch.argmax(F.linear(x1.to(lm_head_w.dtype), lm_head_w), dim=-1)
            h_by_pos = torch.zeros((L, 2048), device=dev, dtype=x1.dtype)
            h_by_pos[1:] = x1
            t_by_pos = [0] + [int(v) for v in t1_all.tolist()]
            gate_mtp_preds.append((t_by_pos, h_by_pos))
    del mtp_opta
    torch.cuda.empty_cache()
    model = TrainableDMTP(cfg, sd, dev)
    del sd
    onp_row = next((r for r in rows if r["is_onp"]), rows[0])
    ts0 = int(onp_row["tstart"])
    L0 = int(onp_row["len"])
    ids0 = onp_row["ids"]
    t160 = onp_row["t16_i"]
    match_cnt = sum(1 for a in range(ts0 + 1, L0 - 8) if int(t160[(a + 1) - ts0, 0]) == int(ids0[a + 2]))
    tot_chk = max(1, (L0 - 8) - (ts0 + 1))
    t16_pct = 100.0 * match_cnt / tot_chk
    print(f"[T16 DMTP SANITY] slot-1 target match = {match_cnt}/{tot_chk} ({t16_pct:.1f}%)", flush=True)
    if t16_pct < 90.0: raise RuntimeError(f"T16 DMTP alignment sanity failed: {t16_pct:.1f}% < 90.0%")
    with torch.no_grad():
        r0 = gate_records[0]
        ids_g0 = r0["ids"].to(dev, dtype=torch.long)
        aux_g0 = r0["aux"].to(dev).reshape(ids_g0.shape[0], -1)
        anc0 = int(r0["prompt_len"])
        t1_g0 = gate_mtp_preds[0][0][anc0]
        hmtp_g0 = gate_mtp_preds[0][1][anc0]
        blk_g0 = torch.full((8,), model.mask_token_id, device=dev, dtype=torch.long)
        blk_g0[0] = ids_g0[anc0]
        blk_g0[1] = t1_g0
        ref0 = DMTPReference(cfg, model.build_ref_sd(dev), dev)
        _, kv_ref = ref0.project_context(aux_g0)
        h_ref = ref0.forward_block(ref0.condition_t1(embed_w[blk_g0], hmtp_g0), kv_ref, anc0, torch.arange(anc0, anc0 + 8, device=dev), False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv_tr = model.project_context(aux_g0)
            h_tr = model.forward_blocks(model.condition_t1_batched(embed_w[blk_g0].unsqueeze(0), hmtp_g0.unsqueeze(0)), kv_tr, torch.tensor([anc0], device=dev), int(ids_g0.shape[0]))
        pdiff = float((h_ref.float() - h_tr[0].float()).abs().max().item())
        print(f"[PARITY SANITY] TrainableDMTP vs DMTPReference max_diff={pdiff:.5f}", flush=True)
        del ref0, kv_ref, kv_tr
    buckets = {
        "jp_pf": [r for r in rows if r["domain"] == "jp" and not r["is_onp"]],
        "jp_onp": [r for r in rows if r["domain"] == "jp" and r["is_onp"]],
        "code": [r for r in rows if r["domain"] == "code"],
        "math": [r for r in rows if r["domain"] == "math"],
    }
    print(
        f"[TRAIN SETUP] init={init_path.name} qat_mats={len(model.qat_meta)} rows={len(rows)} "
        f"(jp_pf={len(buckets['jp_pf'])}, jp_onp={len(buckets['jp_onp'])}, code={len(buckets['code'])}, math={len(buckets['math'])}), "
        f"steps={args.steps}, qat_steps={args.qat_steps}, eval_int4={args.eval_int4}",
        flush=True,
    )
    if args.qat_steps > 0 and len(model.qat_meta) != 42:
        raise RuntimeError(f"Expected 42 QAT linear matrices, got {len(model.qat_meta)}")
    def _eval_maybe_int4(tag: str, run_trim: bool = False) -> dict:
        model.qat_active = False
        if not args.eval_int4:
            return eval_dmtp_gate(tag, model, gate_records, gate_mtp_preds, embed_w, lm_head_w, dev, run_trim=run_trim)
        backups = apply_rht_int4_sim(model, dev)
        try:
            return eval_dmtp_gate(tag, model, gate_records, gate_mtp_preds, embed_w, lm_head_w, dev, run_trim=run_trim)
        finally:
            for sk, bk in backups.items(): model.w[sk].data.copy_(bk)
    history = []
    step0 = _eval_maybe_int4("step_0")
    history.append({"step": 0, **step0})
    for r in rows:
        L = int(r["len"])
        p_len = int(r["tstart"]) + 1
        cands = list(range(p_len, L - 7))
        ids_np = r["ids"]
        t1_p = r["t1_pred"]
        matched = [a for a in cands if int(t1_p[a]) == int(ids_np[a + 1])]
        r["_cands_all"] = cands
        r["_cands_match"] = matched
    train_params = [p for p in model.w.values() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    pos_w = torch.tensor([1.0, 0.80, 0.64, 0.50, 0.38, 0.28], device=dev, dtype=torch.float32)
    pos_w = pos_w / pos_w.sum()
    slot_tgt_off = torch.arange(2, 8, device=dev, dtype=torch.long).unsqueeze(0)
    slot_t16_off = torch.arange(1, 7, device=dev, dtype=torch.long).unsqueeze(0)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    warmup_steps = max(20, int(0.05 * args.steps))
    qat_start = (args.steps - args.qat_steps + 1) if args.qat_steps > 0 else (args.steps + 1)
    def _score_tuple(ev: dict) -> tuple[float, float]:
        if args.eval_int4: return (float(ev["overall"]["sel_AL"]), float(ev["domains"]["jp"]["sel_AL"]))
        return (float(ev["domains"]["jp"]["sel_AL"]), float(ev["domains"]["code"]["sel_AL"]) + float(ev["domains"]["math"]["sel_AL"]))
    best_score = _score_tuple(step0)
    best_sd = model.export_state_dict()
    best_eval = step0
    best_step = 0
    best_unguarded_score = best_score
    best_unguarded_sd = best_sd
    best_unguarded_eval = step0
    best_unguarded_step = 0
    b_choices = ["jp_pf", "jp_onp", "code", "math"]
    b_weights = [0.35, 0.20, 0.25, 0.20]
    t0 = time.perf_counter()
    ema_loss = None
    for step in range(1, args.steps + 1):
        model.train()
        model.qat_active = step >= qat_start
        opt.zero_grad(set_to_none=True)
        if step <= warmup_steps: lr_cur = args.lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups: pg["lr"] = lr_cur
        step_loss = 0.0
        for _ in range(args.grad_accum):
            b_name = rng.choices(b_choices, weights=b_weights, k=1)[0]
            pool = buckets[b_name] or rows
            row = pool[rng.randrange(len(pool))]
            L = int(row["len"])
            ts = int(row["tstart"])
            c_all = row["_cands_all"]
            if not c_all: continue
            c_m = row["_cands_match"]
            n_m = min(len(c_m), max(1, int(round(args.n_blk * 0.8))))
            chosen = rng.sample(c_m, n_m) if n_m > 0 else []
            while len(chosen) < args.n_blk:
                chosen.append(c_all[rng.randrange(len(c_all))])
            chosen.sort()
            anchors = torch.tensor(chosen, device=dev, dtype=torch.long)
            b_blk = len(chosen)
            ids_t = torch.from_numpy(row["ids"]).to(dev, dtype=torch.long)
            aux_raw = np.frombuffer(aux_mm[row["offset"] : row["offset"] + L].tobytes(), dtype=np.float16)
            aux_flat = torch.from_numpy(aux_raw.copy()).to(dev).view(L, -1)
            h_raw = np.frombuffer(mtp_h_mm[row["offset"] : row["offset"] + L].tobytes(), dtype=np.float16)
            h_mtp_seq = torch.from_numpy(h_raw.copy()).to(dev).view(L, 2048)
            blk_ids = torch.full((b_blk, 8), model.mask_token_id, device=dev, dtype=torch.long)
            blk_ids[:, 0] = ids_t[anchors]
            blk_ids[:, 1] = ids_t[anchors + 1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                kv_layers = model.project_context(aux_flat)
                blk_emb = model.condition_t1_batched(embed_w[blk_ids], h_mtp_seq[anchors])
                h_out = model.forward_blocks(blk_emb, kv_layers, anchors, L)
                h_slots = h_out[:, 1:7, :]
                logits = F.linear(h_slots.reshape(-1, model.H).to(lm_head_w.dtype), lm_head_w).float()
            tgt_ids = ids_t[anchors.unsqueeze(1) + slot_tgt_off].reshape(-1)
            log_probs = F.log_softmax(logits, dim=-1)
            ce_per_slot = F.nll_loss(log_probs, tgt_ids, reduction="none").view(b_blk, 6)
            t16_rows = (anchors.unsqueeze(1) + slot_t16_off) - ts
            t16_rows_np = t16_rows.cpu().numpy()
            t16_i = torch.from_numpy(row["t16_i"][t16_rows_np].astype(np.int64)).to(dev).view(-1, 16)
            t16_v = torch.from_numpy(row["t16_v"][t16_rows_np].astype(np.float32)).to(dev).view(-1, 16)
            p_teach = torch.softmax(t16_v, dim=-1)
            kl_per_slot = -(p_teach * log_probs.gather(-1, t16_i)).sum(dim=-1).view(b_blk, 6)
            pred_ids_true = ids_t[anchors.unsqueeze(1) + slot_t16_off].reshape(-1)
            h_proj = F.linear(h_slots.reshape(-1, model.H), model._p("candidate_selector.hidden_projection.weight").float())
            preds = model._p("candidate_selector.predecessor_codebook")[pred_ids_true].float()
            keys16 = model._p("candidate_selector.successor_codebook")[t16_i].float()
            edge16 = torch.einsum("nr,ncr->nc", preds * h_proj, keys16)
            sel_logits16 = logits.gather(-1, t16_i) + edge16
            tgt_match = (t16_i == tgt_ids.unsqueeze(-1))
            has_match = tgt_match.any(dim=-1)
            sel_ce = F.cross_entropy(sel_logits16, tgt_match.float().argmax(dim=-1), reduction="none")
            sel_ce = torch.where(has_match, sel_ce, torch.zeros_like(sel_ce)).view(b_blk, 6)
            mix = 0.30 * ce_per_slot + 0.70 * kl_per_slot + 0.15 * sel_ce
            loss = (mix * pos_w.unsqueeze(0)).sum(dim=-1).mean() / args.grad_accum
            if not torch.isfinite(loss): raise RuntimeError(f"Non-finite loss at step={step}: {loss.item()}")
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        ema_loss = step_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss)
        if step % 100 == 0:
            print(f"  [STEP {step:4d}/{args.steps}] ema_loss={ema_loss:.4f} lr={lr_cur:.2e} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = _eval_maybe_int4(f"step_{step}")
            history.append({"step": step, **ev})
            jp_sel = float(ev["domains"]["jp"]["sel_AL"])
            cd_sel = float(ev["domains"]["code"]["sel_AL"])
            mt_sel = float(ev["domains"]["math"]["sel_AL"])
            sc = _score_tuple(ev)
            guard_ok = (jp_sel >= 2.38 and cd_sel >= 3.80 and mt_sel >= 5.20) if args.eval_int4 else (cd_sel >= 3.60 and mt_sel >= 4.80)
            if sc > best_unguarded_score:
                best_unguarded_score = sc
                best_unguarded_sd = model.export_state_dict()
                best_unguarded_eval = ev
                best_unguarded_step = step
            if guard_ok and sc > best_score:
                best_score = sc
                best_sd = model.export_state_dict()
                best_eval = ev
                best_step = step
    model.qat_active = False
    if best_step == 0 and best_unguarded_step > 0:
        print(f"[WARN] Guarded best stayed at step 0; using unguarded best step={best_unguarded_step} score={best_unguarded_score}", flush=True)
        best_step, best_sd, best_eval, best_score = best_unguarded_step, best_unguarded_sd, best_unguarded_eval, best_unguarded_score
    bad = [k for k, v in best_sd.items() if not torch.isfinite(v.float()).all()]
    if bad: raise RuntimeError(f"Non-finite exported weights: {bad}")
    out_sf = Path(args.out_sf)
    out_sf.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_sd, str(out_sf))
    print(f"[SAVED BEST] step={best_step} score={best_score} (0 NaN/Inf) -> {out_sf}", flush=True)
    for sk, orig_k in model.orig_names.items():
        if sk in model.w: model.w[sk].data.copy_(best_sd[orig_k].to(dev, dtype=torch.float32))
    best_trim = eval_dmtp_gate(f"best_s{best_step}_bf16", model, gate_records, gate_mtp_preds, embed_w, lm_head_w, dev, run_trim=True)
    backups = apply_rht_int4_sim(model, dev)
    int4_eval = eval_dmtp_gate(f"best_s{best_step}_int4", model, gate_records, gate_mtp_preds, embed_w, lm_head_w, dev, run_trim=True)
    for sk, bk in backups.items(): model.w[sk].data.copy_(bk)
    rep = {
        "best_step": best_step,
        "step_0": step0,
        "best_bf16": best_trim,
        "best_int4": int4_eval,
        "history": history,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT SAVED] -> {rep_path}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2 JA Warm-Start Fine-Tuning for Piggy12 DMTP")
    ap.add_argument("--phase", required=True, choices=("harvest", "train"))
    ap.add_argument("--dmtp-dir", default=str(MODELS_DIR / "qwen4-35b-a3b-dmtp"))
    ap.add_argument("--seed-ft-meta", default=str(USER_DATA_DIR / "dflash2_ft_cache" / "meta.pt"))
    ap.add_argument("--cache-dir", default=str(USER_DATA_DIR / "dmtp_ft_cache"))
    ap.add_argument("--gate-cache", default=str(USER_DATA_DIR / "dmtp_gate_cache.pt"))
    ap.add_argument("--out-sf", default=str(USER_DATA_DIR / "dmtp_ja_warmstart.safetensors"))
    ap.add_argument("--report", default=str(USER_DATA_DIR / "bench_reports" / "dmtp_ja_ft_report.json"))
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--mtp", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32-mtp1l.amamtp"))
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--n-blk", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--init-sf", default="")
    ap.add_argument("--qat-steps", type=int, default=0)
    ap.add_argument("--eval-int4", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.phase == "harvest": run_harvest(args)
    else: run_train(args)
if __name__ == "__main__": main()
