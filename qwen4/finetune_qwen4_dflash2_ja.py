# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, gc, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file, save_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import grouped_conv_batched, apply_rope_neox as apply_rope_batched
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
DFLASH2_DIR = MODELS_DIR / "qwen4-35b-a3b-dflash2"
DEFAULT_CACHE_DIR = USER_DATA_DIR / "dflash2_ft_cache"
DEFAULT_GATE_CACHE = USER_DATA_DIR / "dflash2_gate_cache.pt"
DEFAULT_OUT_SF = USER_DATA_DIR / "dflash2_ja_warmstart.safetensors"
DEFAULT_REPORT_PATH = USER_DATA_DIR / "bench_reports" / "dflash2_ja_ft_report.json"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from distill_q4_pflash import (_rht_int4_quant_dequant, build_data_splits, make_rht1024_matrix, rht1024_signs)
from eval_qwen4_dflash2_gate import (CODE_PROBES, JP_SYSTEM, MATH_PROBES, Qwen4AuxHarvester, apply_rope_neox, resolve_hf_dir, rms_norm)

class FullTop16Harvester(Qwen4AuxHarvester):
    def extract_aux_top16(self, full_ids: list[int], tstart: int):
        L = len(full_ids)
        ids_np = np.asarray(full_ids, dtype=np.int32)
        aux_np = np.empty((L, len(self.aux_layers), self.H), dtype=np.uint16)
        hl_np = np.empty((L, self.H), dtype=np.uint16)
        n_log = max(1, L - tstart)
        t16_i = np.empty((n_log, 16), dtype=np.int32)
        t16_v = np.empty((n_log, 16), dtype=np.float32)
        self.lib.qwen4_reset()
        rc = self.lib.qwen4_forward_aux_top16(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            L,
            tstart,
            self.aux_arr,
            len(self.aux_layers),
            aux_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            hl_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            t16_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t16_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != L: return None
        return aux_np, t16_i, t16_v

def run_harvest(args: argparse.Namespace) -> None:
    from eval_qwen4_ja_synergy import JP_PROBES
    from qwen4_server import Qwen4ServingTokenizer
    cfg = json.loads((Path(args.dflash_dir) / "config.json").read_text(encoding="utf-8"))
    aux_layers = [int(x) for x in cfg["dflash_config"]["target_layer_ids"]]
    hf_dir = resolve_hf_dir(args.model_dir)
    tok = Qwen4ServingTokenizer(hf_dir)
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    stop_ids = {eos_id, tok.special_to_id.get("<|endoftext|>", eos_id), 248046, 248044}
    gate_set = set(JP_PROBES[:6]) | set(CODE_PROBES) | set(MATH_PROBES)
    tr_onp, tr_pf, _ = build_data_splits(args.seed, args.max_jp_pf, args.max_onp_jp, args.max_onp_code, args.max_onp_math)
    tr_onp = [(d, u, th) for (d, u, th) in tr_onp if u not in gate_set]
    tr_pf = [(u, a) for (u, a) in tr_pf if u not in gate_set]
    print(f"[DATA] OnPolicy={len(tr_onp)} + Prefill JP={len(tr_pf)} | aux_layers={aux_layers}", flush=True)
    harv = FullTop16Harvester(Path(args.ama), Path(args.ple) if args.ple else None, None, aux_layers=aux_layers, max_ctx=args.max_ctx)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    aux_bin = cache_dir / "aux.f16"
    rows = []
    off = 0
    tot_toks = 0
    t0 = time.perf_counter()
    try:
        with aux_bin.open("wb") as fa:
            onp_kept = 0
            for idx, (dom, prompt, use_th) in enumerate(tr_onp, 1):
                msgs = [{"role": "system", "content": JP_SYSTEM}, {"role": "user", "content": prompt}] if dom == "jp" else [{"role": "user", "content": prompt}]
                p_ids = tok.render_chat_ids(msgs, reasoning_effort="off" if not use_th else "low")
                if len(p_ids) + 20 >= args.max_seq_len: continue
                gen_ids = harv.generate_onpolicy(p_ids, min(args.max_gen, args.max_seq_len - len(p_ids)), stop_ids)
                if len(gen_ids) < 16: continue
                full = (p_ids + gen_ids)[: args.max_seq_len]
                ts = max(1, len(p_ids) - 1)
                res = harv.extract_aux_top16(full, ts)
                if res is None: continue
                aux_np, t16_i, t16_v = res
                fa.write(aux_np.astype(np.uint16, copy=False).tobytes())
                rows.append({
                    "domain": dom,
                    "is_onp": True,
                    "ids": np.asarray(full, dtype=np.int32),
                    "t16_i": t16_i,
                    "t16_v": t16_v.astype(np.float16),
                    "tstart": ts,
                    "offset": off,
                    "len": len(full),
                })
                off += len(full)
                tot_toks += len(full)
                onp_kept += 1
                if idx % 50 == 0 or idx == len(tr_onp):
                    print(f"  [HARVEST on-policy] {idx}/{len(tr_onp)} kept={onp_kept} toks={tot_toks:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
            pf_kept = 0
            for idx, (u, a) in enumerate(tr_pf, 1):
                p_ids = tok.render_chat_ids([{"role": "system", "content": JP_SYSTEM}, {"role": "user", "content": u}], reasoning_effort="off")
                a_ids = tok.tokenize_segment(a, allow_special=False) + [eos_id]
                full = (p_ids + a_ids)[: args.max_seq_len]
                if len(full) < len(p_ids) + 16: continue
                ts = max(1, len(p_ids) - 1)
                res = harv.extract_aux_top16(full, ts)
                if res is None: continue
                aux_np, t16_i, t16_v = res
                fa.write(aux_np.astype(np.uint16, copy=False).tobytes())
                rows.append({
                    "domain": "jp",
                    "is_onp": False,
                    "ids": np.asarray(full, dtype=np.int32),
                    "t16_i": t16_i,
                    "t16_v": t16_v.astype(np.float16),
                    "tstart": ts,
                    "offset": off,
                    "len": len(full),
                })
                off += len(full)
                tot_toks += len(full)
                pf_kept += 1
                if idx % 150 == 0 or idx == len(tr_pf):
                    print(f"  [HARVEST prefill] {idx}/{len(tr_pf)} kept={pf_kept} toks={tot_toks:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        harv.close()
        del harv
        gc.collect()
    torch.save({"H": 2048, "aux_layers": aux_layers, "rows": rows}, cache_dir / "meta.pt")
    print(f"[HARVEST DONE] {len(rows)} seqs ({tot_toks:,} toks) saved -> {cache_dir} in {time.perf_counter()-t0:.1f}s", flush=True)

class TrainableDFlash2(nn.Module):
    def __init__(self, cfg: dict, sd: dict[str, torch.Tensor], device: torch.device):
        super().__init__()
        self.H = int(cfg["hidden_size"])
        self.I = int(cfg["intermediate_size"])
        self.L = int(cfg["num_hidden_layers"])
        self.Hq = int(cfg["num_attention_heads"])
        self.Hkv = int(cfg["num_key_value_heads"])
        self.D = int(cfg["head_dim"])
        self.block_size = int(cfg["block_size"])
        self.swa = int(cfg["sliding_window"])
        self.rope_theta = float(cfg["rope_theta"])
        self.eps = float(cfg["rms_norm_eps"])
        self.taps = int(cfg["dflash_config"]["conv_kernel_size"])
        self.group_size = int(cfg["dflash_config"]["conv_group_size"])
        self.ng = self.H // self.group_size
        self.mask_token_id = int(cfg["dflash_config"]["mask_token_id"])
        self.top_k = int(cfg["dflash_config"]["selector_top_k"])
        self.w = nn.ParameterDict()
        self.safe_names: dict[str, str] = {}
        self.orig_names: dict[str, str] = {}
        frozen_keys = {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}
        for orig_k, v in sd.items():
            sk = orig_k.replace(".", "__")
            self.safe_names[orig_k] = sk
            self.orig_names[sk] = orig_k
            req_grad = orig_k not in frozen_keys
            self.w[sk] = nn.Parameter(v.to(device=device, dtype=torch.bfloat16), requires_grad=req_grad)
    def _p(self, name: str) -> torch.Tensor:
        return self.w[self.safe_names[name]]
    def project_context(self, aux_flat: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        ctx_h = rms_norm(F.linear(aux_flat.to(torch.bfloat16), self._p("fc.weight")), self._p("hidden_norm.weight"), self.eps)
        pos_ctx = torch.arange(ctx_h.shape[0], device=ctx_h.device, dtype=torch.long)
        kv_layers = []
        for l in range(self.L):
            p = f"layers.{l}.self_attn"
            k = F.linear(ctx_h, self._p(f"{p}.k_proj.weight")).view(-1, self.Hkv, self.D)
            k = rms_norm(k, self._p(f"{p}.k_norm.weight"), self.eps)
            k = apply_rope_neox(k, pos_ctx, self.rope_theta)
            v = F.linear(ctx_h, self._p(f"{p}.v_proj.weight")).view(-1, self.Hkv, self.D)
            kv_layers.append((k, v))
        return kv_layers
    def forward_blocks(
        self,
        block_embeds: torch.Tensor,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        anchors: torch.Tensor,
        ctx_total_len: int,
    ) -> torch.Tensor:
        b_blk, b_len, _ = block_embeds.shape
        dev = block_embeds.device
        pos_blk = anchors.unsqueeze(1) + torch.arange(b_len, device=dev, dtype=torch.long).unsqueeze(0)
        pos_ctx = torch.arange(ctx_total_len, device=dev, dtype=torch.long)
        pq = pos_blk.unsqueeze(-1)
        pk_ctx = pos_ctx.view(1, 1, -1)
        dist_ctx = pq - pk_ctx
        valid_ctx = (pk_ctx <= anchors.view(b_blk, 1, 1)) & (dist_ctx >= 0) & (dist_ctx < self.swa)
        valid_blk = torch.tril(torch.ones((b_len, b_len), device=dev, dtype=torch.bool)).unsqueeze(0).expand(b_blk, -1, -1)
        valid = torch.cat((valid_ctx, valid_blk), dim=-1)
        attn_mask = torch.where(valid, 0.0, -1e9).unsqueeze(1)
        rep = self.Hq // self.Hkv
        scale = 1.0 / math.sqrt(self.D)
        h = block_embeds
        for l in range(self.L):
            lp = f"layers.{l}"
            residual = h
            h_n = rms_norm(h, self._p(f"{lp}.input_layernorm.weight"), self.eps)
            ac_delta = F.linear(h_n, self._p(f"{lp}.attention_conv.kernel_projection.weight")).view(b_blk, b_len, 2, self.taps, self.ng)
            h_c = grouped_conv_batched(h_n, self._p(f"{lp}.attention_conv.base_kernel")[0], ac_delta[:, :, 0], self.group_size)
            q = F.linear(h_c, self._p(f"{lp}.self_attn.q_proj.weight")).view(b_blk, b_len, self.Hq, self.D)
            k = F.linear(h_c, self._p(f"{lp}.self_attn.k_proj.weight")).view(b_blk, b_len, self.Hkv, self.D)
            v = F.linear(h_c, self._p(f"{lp}.self_attn.v_proj.weight")).view(b_blk, b_len, self.Hkv, self.D)
            q = apply_rope_batched(rms_norm(q, self._p(f"{lp}.self_attn.q_norm.weight"), self.eps), pos_blk, self.rope_theta)
            k = apply_rope_batched(rms_norm(k, self._p(f"{lp}.self_attn.k_norm.weight"), self.eps), pos_blk, self.rope_theta)
            k_ctx_l, v_ctx_l = ctx_kv[l]
            k_ctx_b = k_ctx_l[:ctx_total_len].unsqueeze(0).expand(b_blk, -1, -1, -1)
            v_ctx_b = v_ctx_l[:ctx_total_len].unsqueeze(0).expand(b_blk, -1, -1, -1)
            k_all = torch.cat((k_ctx_b, k), dim=1).repeat_interleave(rep, dim=2)
            v_all = torch.cat((v_ctx_b, v), dim=1).repeat_interleave(rep, dim=2)
            qh = q.permute(0, 2, 1, 3).float()
            kh = k_all.permute(0, 2, 3, 1).float()
            vh = v_all.permute(0, 2, 1, 3)
            scores = torch.matmul(qh, kh) * scale + attn_mask
            probs = torch.softmax(scores, dim=-1).to(h.dtype)
            attn_out = torch.matmul(probs, vh).permute(0, 2, 1, 3).reshape(b_blk, b_len, self.H)
            attn_out = F.linear(attn_out, self._p(f"{lp}.self_attn.o_proj.weight"))
            h = residual + grouped_conv_batched(attn_out, self._p(f"{lp}.attention_conv.base_kernel")[1], ac_delta[:, :, 1], self.group_size)
            residual = h
            h_n2 = rms_norm(h, self._p(f"{lp}.post_attention_layernorm.weight"), self.eps)
            mc_delta = F.linear(h_n2, self._p(f"{lp}.mlp_conv.kernel_projection.weight")).view(b_blk, b_len, 2, self.taps, self.ng)
            h_m = grouped_conv_batched(h_n2, self._p(f"{lp}.mlp_conv.base_kernel")[0], mc_delta[:, :, 0], self.group_size)
            gate = F.linear(h_m, self._p(f"{lp}.mlp.gate_proj.weight"))
            up = F.linear(h_m, self._p(f"{lp}.mlp.up_proj.weight"))
            mlp_out = F.linear(F.silu(gate) * up, self._p(f"{lp}.mlp.down_proj.weight"))
            h = residual + grouped_conv_batched(mlp_out, self._p(f"{lp}.mlp_conv.base_kernel")[1], mc_delta[:, :, 1], self.group_size)
        return rms_norm(h, self._p("norm.weight"), self.eps)
    @torch.no_grad()
    def select_path_greedy(self, h_slots: torch.Tensor, lm_head_w: torch.Tensor, anchor_token_id: int):
        logits = F.linear(h_slots, lm_head_w).float()
        vals, cand_ids = torch.topk(logits, self.top_k, dim=-1)
        base_greedy = cand_ids[:, 0].tolist()
        h_proj = F.linear(h_slots, self._p("candidate_selector.hidden_projection.weight"))
        pred_ids = torch.cat((torch.full((1, self.top_k), int(anchor_token_id), device=cand_ids.device, dtype=torch.long), cand_ids[:-1]), dim=0)
        preds = self._p("candidate_selector.predecessor_codebook")[pred_ids]
        keys = self._p("candidate_selector.successor_codebook")[cand_ids]
        edge = torch.einsum("lpr,lcr->lpc", preds * h_proj.unsqueeze(1), keys).float()
        scores = vals.unsqueeze(1) + edge
        idx = int(scores[0, 0].argmax().item())
        sel_tokens = [int(cand_ids[0, idx].item())]
        for e in range(1, h_slots.shape[0]):
            idx = int(scores[e, idx].argmax().item())
            sel_tokens.append(int(cand_ids[e, idx].item()))
        return base_greedy, sel_tokens
    def export_state_dict(self) -> dict[str, torch.Tensor]:
        return {self.orig_names[sk]: p.detach().cpu().contiguous() for sk, p in self.w.items()}

@torch.no_grad()
def eval_gate_records(tag: str, model: TrainableDFlash2, records: list[dict], embed_w: torch.Tensor, lm_head_w: torch.Tensor) -> dict:
    model.eval()
    dev = embed_w.device
    by_dom: dict[str, dict] = {}
    for rec in records:
        dom = rec["domain"]
        d = by_dom.setdefault(dom, {
            "seqs": 0,
            "base_steps": 0, "base_toks": 0, "base_hits": [0] * 7,
            "sel_steps": 0, "sel_toks": 0, "sel_hits": [0] * 7,
        })
        d["seqs"] += 1
        ids = rec["ids"].to(dev, dtype=torch.long)
        aux_flat = rec["aux"].to(dev).reshape(ids.shape[0], -1)
        kv_layers = model.project_context(aux_flat)
        p_len = int(rec["prompt_len"])
        mask_id = model.mask_token_id
        for mode in ("base", "sel"):
            pos = p_len
            while pos < ids.shape[0] - 1:
                blk_ids = torch.full((1, 8), mask_id, device=dev, dtype=torch.long)
                blk_ids[0, 0] = ids[pos]
                anchors = torch.tensor([pos], device=dev, dtype=torch.long)
                h_out = model.forward_blocks(embed_w[blk_ids], kv_layers, anchors, pos + 1)
                h_slots = h_out[0, 1:8]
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
    out = {"tag": tag, "domains": {}}
    ab_s = ab_t = as_s = as_t = 0
    for dom in ("jp", "code", "math"):
        if dom not in by_dom: continue
        d = by_dom[dom]
        al_b = d["base_toks"] / max(1, d["base_steps"])
        al_s = d["sel_toks"] / max(1, d["sel_steps"])
        pct_s = [round(100.0 * d["sel_hits"][j] / max(1, d["sel_steps"]), 1) for j in range(7)]
        out["domains"][dom] = {"base_AL": round(al_b, 3), "sel_AL": round(al_s, 3), "sel_slot_pct": pct_s}
        ab_s += d["base_steps"]; ab_t += d["base_toks"]
        as_s += d["sel_steps"]; as_t += d["sel_toks"]
    out["overall"] = {"base_AL": round(ab_t / max(1, ab_s), 3), "sel_AL": round(as_t / max(1, as_s), 3)}
    jp = out["domains"].get("jp", {})
    cd = out["domains"].get("code", {})
    mt = out["domains"].get("math", {})
    print(
        f"  [{tag:<14}] JP={jp.get('base_AL',0):.3f}/{jp.get('sel_AL',0):.3f} {jp.get('sel_slot_pct',[])} | "
        f"Code={cd.get('base_AL',0):.3f}/{cd.get('sel_AL',0):.3f} | "
        f"Math={mt.get('base_AL',0):.3f}/{mt.get('sel_AL',0):.3f} | "
        f"All={out['overall']['base_AL']:.3f}/{out['overall']['sel_AL']:.3f}",
        flush=True,
    )
    return out

@torch.no_grad()
def apply_rht_int4_eval_backup(model: TrainableDFlash2, dev: torch.device) -> dict[str, torch.Tensor]:
    H1024 = make_rht1024_matrix(dev)
    sign_cache: dict[int, torch.Tensor] = {}
    backups: dict[str, torch.Tensor] = {}
    q_cnt = 0
    for orig_k, sk in model.safe_names.items():
        p = model.w[sk]
        if p.ndim == 2 and (p.shape[1] % 1024 == 0) and not orig_k.startswith("candidate_selector."):
            if not any(orig_k.endswith(suf) for suf in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight", "fc.weight")):
                continue
            backups[sk] = p.detach().clone()
            K = p.shape[1]
            if K not in sign_cache: sign_cache[K] = rht1024_signs(K, dev)
            p.copy_(_rht_int4_quant_dequant(p, H1024, sign_cache[K]).to(p.dtype))
            q_cnt += 1
    print(f"[RHT-INT4 SIM] Quantized {q_cnt} linear matrices (block_size=64, RHT-1024)", flush=True)
    return backups

def run_train(args: argparse.Namespace) -> None:
    from distill_qwen4_mtp import _load_hf_tensors
    cache_dir = Path(args.cache_dir)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)
    rows = [r for r in meta["rows"] if r["len"] >= r["tstart"] + 12]
    aux_mm = np.memmap(cache_dir / "aux.f16", dtype=np.uint16, mode="r").reshape(-1, len(meta["aux_layers"]) * int(meta["H"]))
    gate_cache = torch.load(Path(args.gate_cache), map_location="cpu", weights_only=False)
    gate_records = gate_cache["records"]
    cfg = json.loads((Path(args.dflash_dir) / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(Path(args.dflash_dir) / "model.safetensors"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_dir = resolve_hf_dir(args.model_dir)
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    del hf_t
    torch.cuda.empty_cache()
    model = TrainableDFlash2(cfg, sd, dev)
    del sd
    onp_row = next((r for r in rows if r["is_onp"]), rows[0])
    ts0 = int(onp_row["tstart"])
    L0 = int(onp_row["len"])
    ids0 = onp_row["ids"]
    t160 = onp_row["t16_i"]
    match_cnt = sum(1 for pos in range(ts0 + 1, L0 - 1) if int(t160[pos - ts0, 0]) == int(ids0[pos + 1]))
    tot_chk = max(1, (L0 - 1) - (ts0 + 1))
    print(f"[T16 SANITY] on-policy greedy match = {match_cnt}/{tot_chk} ({100.0*match_cnt/tot_chk:.1f}%)", flush=True)
    print(f"[TRAIN SETUP] rows={len(rows)} (onp={sum(r['is_onp'] for r in rows)}, pf={sum(not r['is_onp'] for r in rows)}), steps={args.steps}", flush=True)
    history = []
    step0 = eval_gate_records("step_0", model, gate_records, embed_w, lm_head_w)
    history.append({"step": 0, **step0})
    train_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    pos_w = torch.tensor([1.0, 0.85, 0.72, 0.60, 0.50, 0.42, 0.35], device=dev, dtype=torch.float32)
    pos_w = pos_w / pos_w.sum()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    warmup_steps = max(20, int(0.05 * args.steps))
    best_jp_sel = float(step0["domains"]["jp"]["sel_AL"])
    best_sd = model.export_state_dict()
    best_eval = step0
    best_step = 0
    t0 = time.perf_counter()
    ema_loss = None
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        if step <= warmup_steps: lr_cur = args.lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups: pg["lr"] = lr_cur
        step_loss = 0.0
        for _ in range(args.grad_accum):
            row = rows[rng.randrange(len(rows))]
            L = int(row["len"])
            ts = int(row["tstart"])
            p_len = ts + 1
            if L - 8 < p_len: continue
            ids_t = torch.from_numpy(row["ids"]).to(dev, dtype=torch.long)
            aux_raw = np.frombuffer(aux_mm[row["offset"]: row["offset"] + L].tobytes(), dtype=np.float16)
            aux_flat = torch.from_numpy(aux_raw.copy()).to(dev).view(L, -1)
            max_anchor = L - 8
            cand_anchors = list(range(p_len, max_anchor + 1))
            if len(cand_anchors) >= args.n_blk: chosen = sorted(rng.sample(cand_anchors, args.n_blk))
            else: chosen = sorted(rng.choices(cand_anchors, k=args.n_blk))
            anchors = torch.tensor(chosen, device=dev, dtype=torch.long)
            b_blk = len(chosen)
            blk_ids = torch.full((b_blk, 8), model.mask_token_id, device=dev, dtype=torch.long)
            blk_ids[:, 0] = ids_t[anchors]
            kv_layers = model.project_context(aux_flat)
            h_out = model.forward_blocks(embed_w[blk_ids], kv_layers, anchors, L)
            h_slots = h_out[:, 1:8, :]
            logits = F.linear(h_slots.reshape(-1, model.H), lm_head_w).float()
            slot_off = torch.arange(1, 8, device=dev, dtype=torch.long).unsqueeze(0)
            tgt_ids = ids_t[anchors.unsqueeze(1) + slot_off].reshape(-1)
            log_probs = F.log_softmax(logits, dim=-1)
            ce_per_slot = F.nll_loss(log_probs, tgt_ids, reduction="none").view(b_blk, 7)
            t16_rows = (anchors.unsqueeze(1) + torch.arange(0, 7, device=dev, dtype=torch.long).unsqueeze(0)) - ts
            t16_i = torch.from_numpy(row["t16_i"][t16_rows.cpu().numpy()].astype(np.int64)).to(dev).view(-1, 16)
            t16_v = torch.from_numpy(row["t16_v"][t16_rows.cpu().numpy()].astype(np.float32)).to(dev).view(-1, 16)
            p_teach = torch.softmax(t16_v, dim=-1)
            s_logp_16 = log_probs.gather(-1, t16_i)
            kl_per_slot = -(p_teach * s_logp_16).sum(dim=-1).view(b_blk, 7)
            pred_ids_true = ids_t[(anchors.unsqueeze(1) + torch.arange(0, 7, device=dev, dtype=torch.long).unsqueeze(0))].reshape(-1)
            h_proj = F.linear(h_slots.reshape(-1, model.H), model._p("candidate_selector.hidden_projection.weight"))
            preds = model._p("candidate_selector.predecessor_codebook")[pred_ids_true]
            keys16 = model._p("candidate_selector.successor_codebook")[t16_i]
            edge16 = torch.einsum("nr,ncr->nc", preds * h_proj, keys16).float()
            unary16 = logits.gather(-1, t16_i)
            sel_logits16 = unary16 + edge16
            tgt_match = (t16_i == tgt_ids.unsqueeze(-1))
            has_match = tgt_match.any(dim=-1)
            sel_tgt_idx = tgt_match.float().argmax(dim=-1)
            sel_ce = F.cross_entropy(sel_logits16, sel_tgt_idx, reduction="none")
            sel_ce = torch.where(has_match, sel_ce, torch.zeros_like(sel_ce)).view(b_blk, 7)
            mix = 0.30 * ce_per_slot + 0.70 * kl_per_slot + 0.10 * sel_ce
            loss = (mix * pos_w.unsqueeze(0)).sum(dim=-1).mean() / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        ema_loss = step_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss)
        if step % 100 == 0:
            print(f"  [STEP {step:4d}/{args.steps}] ema_loss={ema_loss:.4f} lr={lr_cur:.2e} ({time.perf_counter()-t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_gate_records(f"step_{step}", model, gate_records, embed_w, lm_head_w)
            history.append({"step": step, **ev})
            jp_sel = float(ev["domains"]["jp"]["sel_AL"])
            cd_sel = float(ev["domains"]["code"]["sel_AL"])
            mt_sel = float(ev["domains"]["math"]["sel_AL"])
            if jp_sel > best_jp_sel and cd_sel >= 2.85 and mt_sel >= 3.90:
                best_jp_sel = jp_sel
                best_eval = ev
                best_step = step
                best_sd = model.export_state_dict()
    out_sf = Path(args.out_sf)
    out_sf.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_sd, str(out_sf))
    print(f"[SAVED BEST] step={best_step} JP Sel AL={best_jp_sel:.3f} -> {out_sf}", flush=True)
    for sk, orig_k in model.orig_names.items(): model.w[sk].data.copy_(best_sd[orig_k].to(dev))
    backups = apply_rht_int4_eval_backup(model, dev)
    int4_eval = eval_gate_records(f"best_s{best_step}_int4", model, gate_records, embed_w, lm_head_w)
    for sk, bk in backups.items(): model.w[sk].data.copy_(bk)
    rep = {
        "best_step": best_step,
        "best_bf16": best_eval,
        "best_int4": int4_eval,
        "step_0": step0,
        "history": history,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT SAVED] -> {rep_path}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser(description="Japanese Warm-Start Fine-Tuning Gate for DFlash2")
    ap.add_argument("--phase", required=True, choices=("harvest", "train"))
    ap.add_argument("--dflash-dir", default=str(DFLASH2_DIR))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--gate-cache", default=str(DEFAULT_GATE_CACHE))
    ap.add_argument("--out-sf", default=str(DEFAULT_OUT_SF))
    ap.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=288)
    ap.add_argument("--max-gen", type=int, default=160)
    ap.add_argument("--max-jp-pf", type=int, default=600)
    ap.add_argument("--max-onp-jp", type=int, default=120)
    ap.add_argument("--max-onp-code", type=int, default=100)
    ap.add_argument("--max-onp-math", type=int, default=60)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--n-blk", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.phase == "harvest": run_harvest(args)
    else: run_train(args)
if __name__ == "__main__": main()
