from __future__ import annotations
import argparse, ctypes, gc, json, math, random, struct, sys, time
from pathlib import Path
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import is_non_jis_cjk as _is_non_jis_cjk, load_ja_samples as _load_ja_samples, load_anchor_samples as _load_anchor_samples, rht_signs as _rht_signs, rht_i4_ste as _rht_i4_ste, rmsnorm_1pw as _rmsnorm_1pw, rotate_half as _rotate_half, load_hf_tensors as _load_hf_tensors, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
for p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if p not in sys.path: sys.path.insert(0, p)

class Qwen4BackboneDumper:
    def __init__(self, ama_path: Path, ple_path: Path | None, kv_bits: int = 4, max_ctx: int = 4096):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; run qwen4/qwen4_portable.py build first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        ok = self.lib.qwen4_init(str(ama_path).encode("utf-8"), str(ple_path).encode("utf-8") if ple_path else b"", int(kv_bits), int(max_ctx))
        if not ok: raise RuntimeError(f"qwen4_init failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.V = int(info[2])
        self.hc = int(info[4])
    def dump_sequence(self, ids: list[int], tstart: int):
        import numpy as np
        L = len(ids)
        if L < tstart + 4: return None
        ids_np = np.asarray(ids, dtype=np.int32)
        h_buf = np.empty((L, self.hc * self.H), dtype=np.float16)
        n_log = L - 1
        t16_i = np.empty((n_log, 16), dtype=np.int32)
        t16_v = np.empty((n_log, 16), dtype=np.float32)
        nll_sum = ctypes.c_double()
        nll_cnt = ctypes.c_int32()
        self.lib.qwen4_reset()
        rc1 = self.lib.qwen4_forward_hidden(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            h_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        self.lib.qwen4_reset()
        rc2 = self.lib.qwen4_prefill_top16(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            1,
            t16_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t16_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(nll_sum),
            ctypes.byref(nll_cnt),
        )
        if rc1 != L or rc2 != L: return None
        return {"ids": ids_np, "h_bb": h_buf, "t16_i": t16_i, "t16_v": t16_v, "tstart": int(tstart)}
    def close(self) -> None:
        try:
            self.lib.qwen4_shutdown()
        except Exception:
            pass

def _apply_rope(x, cos, sin):
    import torch
    rot = cos.shape[-1]
    xr, xn = x[..., :rot], x[..., rot:]
    xr = xr * cos + _rotate_half(xr) * sin
    return torch.cat((xr, xn), dim=-1)

def _save_mtp1l_fast_ama(base_mtp: Path, out_mtp: Path, model_weights: dict[str, "torch.Tensor"], dev: str) -> None:
    import torch
    from qwen4_portable import _make_wa, align_up, make_rht_matrix, quant_fp8_nd, quant_rht_i4
    hfmt = "<8s10I5Q5I2f18IQ"
    rfmt = "<96sII4Q6Q"
    hsz = struct.calcsize(hfmt)
    rsz = struct.calcsize(rfmt)
    raw_hdr = base_mtp.read_bytes()[:hsz]
    hdr_vals = list(struct.unpack(hfmt, raw_hdr))
    num_base = int(hdr_vals[10])
    p_off_old = int(hdr_vals[14])
    rht_names = {
        "mtp.fc_embedding.weight",
        "mtp.layers.0.self_attn.qkv_proj.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    }
    fp8_names = {
        "mtp.fc_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    }
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    all_items = []
    with base_mtp.open("rb") as bf:
        for ti in range(num_base):
            bf.seek(hsz + ti * rsz)
            r = list(struct.unpack(rfmt, bf.read(rsz)))
            nm = r[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            if nm.startswith("mtp.e4l1."): continue
            if nm in model_weights:
                t = model_weights[nm].detach()
                if nm in rht_names: dt, sh, db, sb = quant_rht_i4(t, H512, H1024, dev)
                elif nm in fp8_names: dt, sh, db, sb = quant_fp8_nd(t)
                else:
                    sh = list(t.shape)
                    db = t.to(torch.float16).contiguous().cpu().numpy().tobytes()
                    dt, sb = 0, b""
                all_items.append((nm, dt, len(sh), (sh + [1, 1, 1, 1])[:4], db, sb))
            else:
                bf.seek(p_off_old + r[7])
                db = bf.read(r[8])
                sb = b""
                if r[10] > 0:
                    bf.seek(p_off_old + r[9])
                    sb = bf.read(r[10])
                all_items.append((nm, r[1], r[2], r[3:7], db, sb))
    v_off = align_up(hsz + len(all_items) * rsz, 4096)
    p_off = align_up(v_off, 4096)
    out_mtp.parent.mkdir(parents=True, exist_ok=True)
    with out_mtp.open("wb") as out_f:
        out_f.seek(p_off)
        wa, cur = _make_wa(out_f, p_off)
        final_recs = []
        for nm, dt, ndim, sh4, db, sb in all_items:
            do, dl = wa(db)
            so, sl = wa(sb)
            final_recs.append((nm.encode("utf-8")[:95], dt, ndim, sh4, do, dl, so, sl, 0, 0))
        tp = cur[0] - p_off
        hdr_vals[4] = 1
        hdr_vals[10] = len(final_recs)
        hdr_vals[12] = v_off
        hdr_vals[14] = p_off
        hdr_vals[15] = tp
        out_f.seek(0)
        out_f.write(struct.pack(hfmt, *hdr_vals))
        for r in final_recs: out_f.write(struct.pack(rfmt, r[0].ljust(96, b"\x00"), r[1], r[2], *r[3], *r[4:]))
    print(f"[QWEN4 OPTION-A MTP-1L] Saved -> {out_mtp} ({tp / (1024**2):.1f} MB | tensors={len(final_recs)} | layers=1)")

def main() -> None:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from qwen4_portable import make_rht_matrix
    from qwen4_server import Qwen4ServingTokenizer
    ap = argparse.ArgumentParser(description="Option A: Distill Qwen4 1-Layer MTP for JA LoRA (TV-0.6 + Soft-KL + RHT-INT4 QAT)")
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--base-mtp", default=str(MODELS_DIR / "qwen4-35b-a3b.amamtp"))
    ap.add_argument("--mtp-hf-dir", default="")
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--ja-jsonl", default=str(USER_DATA_DIR / "jp_stream_prefill.jsonl"))
    ap.add_argument("--anchor-jsonl", default=str(USER_DATA_DIR / "calib_3dom_hv2.jsonl"))
    ap.add_argument("--shortlist", default=str(USER_DATA_DIR / "qwen4_shortlist_ja_lora_24k_i4.bin"))
    ap.add_argument("--out", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32-mtp1l.amamtp"))
    ap.add_argument("--max-ja", type=int, default=700)
    ap.add_argument("--max-anchor", type=int, default=80)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--qat-steps", type=int, default=100)
    ap.add_argument("--min-base-d1", type=float, default=45.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.model_dir:
        snaps = [
            d for d in sorted((HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots").glob("*"))
            if (d / "config.json").exists()
            and ((d / "tokenizer.json").exists() or (d / "tokenizer-compat" / "tokenizer.json").exists())
            and any(d.glob("*.safetensors"))
        ]
        if not snaps: raise FileNotFoundError("Pass --model-dir to Qwen4 HF snapshot")
        hf_dir = max(snaps, key=lambda d: len(list(d.glob("*.safetensors"))))
    else: hf_dir = Path(args.model_dir)
    rcfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = {**rcfg, **rcfg.get("text_config", {})}
    mcfg = cfg.get("mtp") or {}
    H = int(cfg.get("hidden_size", 2048))
    hc = int(cfg.get("hc_count", 4))
    Hq = int(cfg.get("num_attention_heads", 16))
    Hkv = int(cfg.get("num_key_value_heads", 2))
    D = int(cfg.get("head_dim", 256))
    top_k = int(cfg.get("num_experts_per_tok", 8))
    norm_topk = bool(cfg.get("norm_topk_prob", True))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rp_cfg = cfg.get("rope_parameters", {}) or {}
    rot = int(round(D * float(rp_cfg.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))))
    rtheta = float(mcfg.get("rope_theta", rp_cfg.get("rope_theta", cfg.get("rope_theta", 10000000.0))))
    tok = Qwen4ServingTokenizer(hf_dir)
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    ja_rows = _load_ja_samples(Path(args.ja_jsonl), args.max_ja, args.seed)
    anc_rows = _load_anchor_samples(Path(args.anchor_jsonl), args.max_anchor, args.seed)
    print(f"[DATA] Loaded {len(ja_rows)} JA pairs + {len(anc_rows)} Code/Math anchors")
    seqs: list[tuple[list[int], int]] = []
    for u, a in ja_rows + anc_rows:
        pref = tok.render_chat_ids([{"role": "user", "content": u}], enable_thinking=False)
        ans = tok.tokenize_segment(a, allow_special=False) + [eos_id]
        full = (pref + ans)[: args.max_seq_len]
        if len(full) >= len(pref) + 6: seqs.append((full, max(1, len(pref) - 1)))
    rng = random.Random(args.seed)
    rng.shuffle(seqs)
    n_tr = max(1, int(len(seqs) * 0.90))
    tr_seqs, va_seqs = seqs[:n_tr], seqs[n_tr:]
    t0 = time.perf_counter()
    dumper = Qwen4BackboneDumper(Path(args.ama), Path(args.ple) if args.ple else None, kv_bits=4, max_ctx=max(4096, args.max_seq_len + 64))
    train_data, val_data = [], []
    for idx, (ids, ts) in enumerate(tr_seqs, 1):
        rec = dumper.dump_sequence(ids, ts)
        if rec is not None: train_data.append(rec)
        if idx % 150 == 0 or idx == len(tr_seqs): print(f"  [DUMP-train] {idx}/{len(tr_seqs)} ({len(train_data)} seqs)")
    for ids, ts in va_seqs:
        rec = dumper.dump_sequence(ids, ts)
        if rec is not None: val_data.append(rec)
    dumper.close()
    del dumper
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f"[STAGE1 DUMP DONE] {time.perf_counter()-t0:.1f}s | train={len(train_data)} seqs | val={len(val_data)} seqs")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    mtp_hf_dir = Path(args.mtp_hf_dir) if args.mtp_hf_dir else None
    hf_t = _load_hf_tensors(hf_dir, args.lora, dev, mtp_hf_dir=mtp_hf_dir)
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    sl_ids_t = None
    sl_path = Path(args.shortlist)
    if sl_path.exists():
        raw_sl = sl_path.read_bytes()
        if len(raw_sl) >= 32 and raw_sl[:8] == b"E4SLI400":
            vs_sl = struct.unpack("<I", raw_sl[8:12])[0]
            sl_ids_t = torch.from_numpy(np.frombuffer(raw_sl, dtype=np.int32, count=vs_sl, offset=32).copy()).to(dev, dtype=torch.long)
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    s512 = _rht_signs(512, dev)
    s1024_h = _rht_signs(H, dev)
    s1024_qd = _rht_signs(Hq * D, dev)
    inv_freq = 1.0 / (rtheta ** (torch.arange(0, rot, 2, device=dev, dtype=torch.float32) / float(rot)))
    pos_arange = torch.arange(args.max_seq_len + 8, device=dev, dtype=torch.float32)
    freqs = torch.outer(pos_arange, inv_freq)
    cos_all = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin_all = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    def _lin_w(x, w_p, qat: bool):
        if not qat: return F.linear(x, w_p)
        K = w_p.shape[1]
        if K == 512: wq = _rht_i4_ste(w_p, H512, s512, 512)
        elif K == H: wq = _rht_i4_ste(w_p, H1024, s1024_h, 1024)
        elif K == Hq * D: wq = _rht_i4_ste(w_p, H1024, s1024_qd, 1024)
        else: wq = w_p.float()
        return F.linear(x.float(), wq).type_as(x)
    class MtpLayer0Train(nn.Module):
        def __init__(self, st: dict[str, torch.Tensor]):
            super().__init__()
            p = "mtp.layers.0"
            self.register_buffer("pre_norm_h", st["mtp.pre_fc_norm_hidden.weight"].float())
            self.register_buffer("pre_norm_e", st["mtp.pre_fc_norm_embedding.weight"].float())
            self.fc_embedding = nn.Parameter(st["mtp.fc_embedding.weight"].float())
            self.fc_hidden = nn.Parameter(st["mtp.fc_hidden.weight"].float())
            self.register_buffer("attn_hc_norm", st[f"{p}.attn_hyper_connection.hc_norm.weight"].float())
            self.attn_hc_dn = nn.Parameter(st[f"{p}.attn_hyper_connection.input_mix_weight_down.weight"].float())
            self.attn_hc_up = nn.Parameter(st[f"{p}.attn_hyper_connection.input_mix_weight_up.weight"].float())
            self.register_buffer("attn_hc_inj", st[f"{p}.attn_hyper_connection.block_inject_weight.weight"].float())
            qkv_cat = torch.cat(
                [st[f"{p}.self_attn.q_proj.weight"], st[f"{p}.self_attn.k_proj.weight"], st[f"{p}.self_attn.v_proj.weight"]],
                dim=0,
            ).float()
            self.qkv_proj = nn.Parameter(qkv_cat)
            self.o_proj = nn.Parameter(st[f"{p}.self_attn.o_proj.weight"].float())
            self.register_buffer("q_norm", st[f"{p}.self_attn.q_norm.weight"].float())
            self.register_buffer("k_norm", st[f"{p}.self_attn.k_norm.weight"].float())
            self.register_buffer("mlp_hc_norm", st[f"{p}.mlp_hyper_connection.hc_norm.weight"].float())
            self.mlp_hc_dn = nn.Parameter(st[f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"].float())
            self.mlp_hc_up = nn.Parameter(st[f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"].float())
            self.register_buffer("mlp_hc_inj", st[f"{p}.mlp_hyper_connection.block_inject_weight.weight"].float())
            self.sh_gate = nn.Parameter(st[f"{p}.mlp.shared_expert.gate_proj.weight"].float())
            self.sh_up = nn.Parameter(st[f"{p}.mlp.shared_expert.up_proj.weight"].float())
            self.sh_dn = nn.Parameter(st[f"{p}.mlp.shared_expert.down_proj.weight"].float())
            self.register_buffer("sh_sg_w", st[f"{p}.mlp.shared_expert_gate.weight"].float())
            self.router_w = nn.Parameter(st[f"{p}.mlp.gate.weight"].float())
            self.register_buffer("experts_gu", st[f"{p}.mlp.experts.gate_up_proj"].to(torch.bfloat16))
            self.register_buffer("experts_dn", st[f"{p}.mlp.experts.down_proj"].to(torch.bfloat16))
            self.register_buffer("mix_hc_norm", st["mtp.hyper_connection_mixer.hc_norm.weight"].float())
            self.mix_hc_dn = nn.Parameter(st["mtp.hyper_connection_mixer.input_mix_weight_down.weight"].float())
            self.mix_hc_up = nn.Parameter(st["mtp.hyper_connection_mixer.input_mix_weight_up.weight"].float())
        def _gr(self, h_s, norm_w, dn_w, up_w, inj_w):
            hn = _rmsnorm_1pw(h_s, norm_w.view(hc, H), eps).view(-1, hc * H)
            wd = F.silu(F.linear(hn, dn_w) / float(hc))
            wu = torch.sigmoid(F.linear(wd, up_w)).view(-1, hc, H)
            mixed = (wu * hn.view(-1, hc, H)).mean(dim=1)
            if inj_w is None: return mixed, None
            inj = 2.0 * torch.sigmoid(F.linear(hn, inj_w) / float(hc))
            return mixed, inj
        def forward_step(self, h_in_stream, tok_ids, pos_ids, prev_kvs: list[tuple[torch.Tensor, torch.Tensor]], qat: bool):
            S = tok_ids.shape[0]
            hn_full = _rmsnorm_1pw(h_in_stream, self.pre_norm_h, eps).view(S, hc, H)
            emb_raw = embed_w[tok_ids].float()
            en = _rmsnorm_1pw(emb_raw, self.pre_norm_e, eps)
            fc_e = _lin_w(en, self.fc_embedding, qat)
            fc_h = F.linear(hn_full, self.fc_hidden)
            h_cur = fc_h + fc_e.unsqueeze(1)
            xm, inj_a = self._gr(h_cur, self.attn_hc_norm, self.attn_hc_dn, self.attn_hc_up, self.attn_hc_inj)
            qkv = _lin_w(xm, self.qkv_proj, qat)
            q_end = Hq * D * 2
            k_end = q_end + Hkv * D
            q_gate = qkv[:, :q_end].view(S, Hq, 2 * D)
            q_raw, gate = q_gate.chunk(2, dim=-1)
            k_raw = qkv[:, q_end:k_end].view(S, Hkv, D)
            v_cur = qkv[:, k_end:].view(S, Hkv, D).transpose(0, 1)
            cos = cos_all[pos_ids].unsqueeze(1)
            sin = sin_all[pos_ids].unsqueeze(1)
            q_cur = _apply_rope(_rmsnorm_1pw(q_raw, self.q_norm, eps), cos, sin).transpose(0, 1)
            k_cur = _apply_rope(_rmsnorm_1pw(k_raw, self.k_norm, eps), cos, sin).transpose(0, 1)
            rep = Hq // Hkv
            scale = D ** -0.5
            if not prev_kvs:
                kr = k_cur.repeat_interleave(rep, dim=0)
                vr = v_cur.repeat_interleave(rep, dim=0)
                scores = torch.matmul(q_cur, kr.transpose(-2, -1)) * scale
                cmask = torch.tril(torch.ones((S, S), device=q_cur.device, dtype=torch.bool))
                scores = scores.masked_fill(~cmask.unsqueeze(0), float("-inf"))
                aw = torch.softmax(scores, dim=-1)
                attn_out = torch.matmul(aw, vr).transpose(0, 1).contiguous().view(S, Hq * D)
            else:
                k0, v0 = prev_kvs[0]
                kr0 = k0[:, :S].repeat_interleave(rep, dim=0)
                vr0 = v0[:, :S].repeat_interleave(rep, dim=0)
                sc_hist = torch.matmul(q_cur, kr0.transpose(-2, -1)) * scale
                cmask = torch.tril(torch.ones((S, S), device=q_cur.device, dtype=torch.bool))
                sc_hist = sc_hist.masked_fill(~cmask.unsqueeze(0), float("-inf"))
                sc_extra = []
                v_extra = []
                for kp, vp in prev_kvs[1:]:
                    krp = kp[:, :S].repeat_interleave(rep, dim=0)
                    vrp = vp[:, :S].repeat_interleave(rep, dim=0)
                    sc_extra.append((q_cur * krp).sum(dim=-1, keepdim=True) * scale)
                    v_extra.append(vrp)
                krc = k_cur.repeat_interleave(rep, dim=0)
                vrc = v_cur.repeat_interleave(rep, dim=0)
                sc_extra.append((q_cur * krc).sum(dim=-1, keepdim=True) * scale)
                v_extra.append(vrc)
                all_sc = torch.cat([sc_hist] + sc_extra, dim=-1)
                aw = torch.softmax(all_sc, dim=-1)
                attn_hist = torch.matmul(aw[:, :, :S], vr0)
                attn_acc = attn_hist
                for idx_e, ve in enumerate(v_extra): attn_acc = attn_acc + aw[:, :, S + idx_e : S + idx_e + 1] * ve
                attn_out = attn_acc.transpose(0, 1).contiguous().view(S, Hq * D)
            attn_out = attn_out * torch.sigmoid(gate.reshape(S, Hq * D))
            o_out = _lin_w(attn_out, self.o_proj, qat)
            h_mid = h_cur + o_out.unsqueeze(1) * inj_a.unsqueeze(-1)
            xm2, inj_m = self._gr(h_mid, self.mlp_hc_norm, self.mlp_hc_dn, self.mlp_hc_up, self.mlp_hc_inj)
            sh = _lin_w(F.silu(_lin_w(xm2, self.sh_gate, qat)) * _lin_w(xm2, self.sh_up, qat), self.sh_dn, qat)
            sh = torch.sigmoid(F.linear(xm2, self.sh_sg_w)) * sh
            r_probs = F.softmax(F.linear(xm2, self.router_w), dim=-1)
            top_w, top_i = torch.topk(r_probs, top_k, dim=-1)
            if norm_topk: top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            xm2_bf = xm2.to(torch.bfloat16)
            flat_i = top_i.reshape(-1)
            flat_w = top_w.reshape(-1)
            groups: dict[int, list[int]] = {}
            for p_idx, e_id in enumerate(flat_i.tolist()): groups.setdefault(e_id, []).append(p_idx)
            moe_out = torch.zeros(S, H, device=xm2.device, dtype=torch.float32)
            for e_id, idxs in groups.items():
                idx_t = torch.tensor(idxs, device=xm2.device, dtype=torch.long)
                tok_t = idx_t // top_k
                xt = xm2_bf[tok_t]
                gu = F.linear(xt, self.experts_gu[e_id])
                g, u = gu.chunk(2, dim=-1)
                dn = F.linear(F.silu(g) * u, self.experts_dn[e_id]).float()
                moe_out.index_add_(0, tok_t, dn * flat_w[idx_t].unsqueeze(-1))
            h_out = h_mid + (moe_out + sh).unsqueeze(1) * inj_m.unsqueeze(-1)
            x_out, _ = self._gr(h_out, self.mix_hc_norm, self.mix_hc_dn, self.mix_hc_up, None)
            return h_out.view(S, hc * H), x_out, k_cur, v_cur
    mtp = MtpLayer0Train(hf_t).to(dev)
    del hf_t
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    def run_multi_depth(rec: dict, qat: bool):
        ids_t = torch.from_numpy(rec["ids"]).to(dev, dtype=torch.long)
        h_bb = torch.from_numpy(rec["h_bb"]).to(dev).float()
        t16_i = torch.from_numpy(rec["t16_i"]).to(dev, dtype=torch.long)
        t16_v = torch.from_numpy(rec["t16_v"]).to(dev, dtype=torch.float32)
        L = int(ids_t.shape[0])
        a0 = max(0, int(rec["tstart"]) - 1)
        pos_full = torch.arange(1, L, device=dev, dtype=torch.long)
        h1, x1, k1, v1 = mtp.forward_step(h_bb[:-1], ids_t[1:], pos_full, [], qat)
        out = [(x1[a0 : L - 2], t16_i[a0 : L - 2], t16_v[a0 : L - 2])]
        if L - 3 > a0:
            h2, x2, k2, v2 = mtp.forward_step(h1[:-1], ids_t[2:], pos_full[1:], [(k1, v1)], qat)
            out.append((x2[a0 : L - 3], t16_i[a0 + 1 : L - 2], t16_v[a0 + 1 : L - 2]))
        else: out.append(None)
        if L - 4 > a0:
            _, x3, _, _ = mtp.forward_step(h2[:-1], ids_t[3:], pos_full[2:], [(k1, v1), (k2, v2)], qat)
            out.append((x3[a0 : L - 4], t16_i[a0 + 2 : L - 2], t16_v[a0 + 2 : L - 2]))
        else: out.append(None)
        return out
    @torch.no_grad()
    def eval_val(tag: str, qat: bool = False):
        stats = {1: [0, 0, 0.0], 2: [0, 0, 0.0], 3: [0, 0, 0.0]}
        sl_hits, sl_tot = 0, 0
        for rec in val_data:
            res = run_multi_depth(rec, qat=qat)
            for d_idx, item in enumerate(res, 1):
                if item is None: continue
                x_d, ti_d, tv_d = item
                if x_d.shape[0] == 0: continue
                logits = F.linear(x_d.to(torch.bfloat16), lm_head_w).float()
                pred = logits.argmax(dim=-1)
                stats[d_idx][0] += int((pred == ti_d[:, 0]).sum().item())
                stats[d_idx][1] += int(x_d.shape[0])
                p06 = F.softmax(tv_d / 0.6, dim=-1)
                q06 = F.softmax(logits / 0.6, dim=-1).gather(1, ti_d)
                stats[d_idx][2] += float(torch.minimum(p06, q06).sum(dim=-1).sum().item())
                if d_idx == 1 and sl_ids_t is not None:
                    sl_p = sl_ids_t[logits[:, sl_ids_t].argmax(dim=-1)]
                    sl_hits += int((sl_p == ti_d[:, 0]).sum().item())
                    sl_tot += int(x_d.shape[0])
        top1 = {d: 100.0 * s[0] / max(1, s[1]) for d, s in stats.items()}
        acc06 = {d: s[2] / max(1, s[1]) for d, s in stats.items()}
        sl_str = f" | sl={100.0*sl_hits/max(1,sl_tot):.2f}%" if sl_tot > 0 else ""
        print(
            f"  [EVAL {tag}] d1={top1[1]:.2f}% d2={top1[2]:.2f}% d3={top1[3]:.2f}%{sl_str} | "
            f"acc06=({acc06[1]:.3f}, {acc06[2]:.3f}, {acc06[3]:.3f})"
        )
        return top1, acc06
    t1_base, _ = eval_val("STEP0-BASE", qat=False)
    if t1_base[1] < args.min_base_d1:
        raise RuntimeError(f"PyTorch STEP0-BASE parity gate failed: d1={t1_base[1]:.2f}% < {args.min_base_d1:.1f}%")
    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, weight_decay=1e-4)
    depth_w = (1.0, 0.70, 0.50)
    qat_start = max(1, args.steps - args.qat_steps + 1)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        lr_c = args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, args.steps)))
        for pg in opt.param_groups: pg["lr"] = lr_c
        use_qat = step >= qat_start
        step_loss_v, step_tv_v, tv_n = 0.0, 0.0, 0
        for _ in range(args.grad_accum):
            rec = train_data[rng.randrange(len(train_data))]
            res = run_multi_depth(rec, qat=use_qat)
            tot_l = torch.zeros((), device=dev, dtype=torch.float32)
            w_sum = 0.0
            for dw, item in zip(depth_w, res):
                if item is None: continue
                x_d, ti_d, tv_d = item
                if x_d.shape[0] == 0: continue
                logits = F.linear(x_d.to(torch.bfloat16), lm_head_w).float()
                log_p = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
                g_logp = log_p.gather(1, ti_d)
                t_prob = F.softmax(tv_d, dim=-1)
                t_logp = F.log_softmax(tv_d, dim=-1)
                kl10 = (t_prob * (t_logp - g_logp)).sum(dim=-1)
                ce = -g_logp[:, 0]
                p06 = F.softmax(tv_d / 0.6, dim=-1)
                q06 = F.softmax(logits / 0.6, dim=-1).gather(1, ti_d)
                tv06 = 1.0 - torch.minimum(p06, q06).sum(dim=-1)
                ld = (0.50 * kl10 + 0.35 * tv06 + 0.15 * ce).mean()
                tot_l = tot_l + dw * ld
                w_sum += dw
                step_tv_v += float(tv06.mean().item())
                tv_n += 1
            if w_sum > 0.0:
                loss_norm = (tot_l / w_sum) / float(args.grad_accum)
                loss_norm.backward()
                step_loss_v += float((tot_l / w_sum).item()) / float(args.grad_accum)
        torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 75 == 0 or step == args.steps:
            print(f"  [OPT-A {step:3d}/{args.steps}] qat={int(use_qat)} lr={lr_c:.2e} loss={step_loss_v:.4f} tv06={step_tv_v/max(1,tv_n):.4f}")
        if step == args.steps // 2: eval_val("MID", qat=False)
    eval_val("FINAL-FP32", qat=False)
    eval_val("FINAL-QAT", qat=True)
    p = "mtp.layers.0"
    export_map = {
        "mtp.fc_embedding.weight": mtp.fc_embedding,
        "mtp.fc_hidden.weight": mtp.fc_hidden,
        f"{p}.attn_hyper_connection.input_mix_weight_down.weight": mtp.attn_hc_dn,
        f"{p}.attn_hyper_connection.input_mix_weight_up.weight": mtp.attn_hc_up,
        f"{p}.self_attn.qkv_proj.weight": mtp.qkv_proj,
        f"{p}.self_attn.o_proj.weight": mtp.o_proj,
        f"{p}.mlp_hyper_connection.input_mix_weight_down.weight": mtp.mlp_hc_dn,
        f"{p}.mlp_hyper_connection.input_mix_weight_up.weight": mtp.mlp_hc_up,
        f"{p}.mlp.shared_expert.gate_proj.weight": mtp.sh_gate,
        f"{p}.mlp.shared_expert.up_proj.weight": mtp.sh_up,
        f"{p}.mlp.shared_expert.down_proj.weight": mtp.sh_dn,
        f"{p}.mlp.gate.weight": mtp.router_w,
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": mtp.mix_hc_dn,
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": mtp.mix_hc_up,
    }
    del embed_w, lm_head_w
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    from safetensors import safe_open
    from qwen4_portable import _norm_key
    idx_src_dir = mtp_hf_dir if mtp_hf_dir is not None else hf_dir
    for sf in sorted(idx_src_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if _norm_key(k) == f"{p}.self_attn.indexer.index_qk_proj.weight":
                    export_map[f"{p}.self_attn.indexer.index_qk_proj.weight"] = f.get_tensor(k).to(dev, dtype=torch.bfloat16)
                    break
    _save_mtp1l_fast_ama(Path(args.base_mtp), Path(args.out), export_map, dev)
if __name__ == "__main__": main()
