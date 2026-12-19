# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, ctypes, json, math, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import resolve_hf_dir, rms_norm, apply_rope_neox, grouped_conv_step, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
DFLASH2_DIR = MODELS_DIR / "qwen4-35b-a3b-dflash2"
DEFAULT_CACHE_PATH = USER_DATA_DIR / "dflash2_gate_cache.pt"
DEFAULT_REPORT_PATH = USER_DATA_DIR / "bench_reports" / "dflash2_gate_report.json"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
JP_SYSTEM = "あなたは親切で正確な日本語アシスタントです。自然な日本語で回答してください。"
CODE_PROBES = [
    "Write a clean, well-commented Python implementation of Dijkstra's shortest path algorithm using heapq, handling disconnected nodes cleanly.",
    "Implement a thread-safe LRU cache in modern C++20 with O(1) get and put operations using std::list, std::unordered_map, and std::mutex.",
    "Write Python functions serialize(root) and deserialize(data) to encode and decode a binary tree using preorder traversal with null markers.",
    "Write a Python function merge_intervals(intervals) that merges all overlapping intervals and returns the sorted non-overlapping list with unit tests.",
]
MATH_PROBES = [
    "A store sells notebooks for $3 each and pens for $2 each. Maya buys 14 items in total and spends $35. How many notebooks and how many pens did she buy? Show all steps.",
    "Prove by mathematical induction that sum_{k=1}^{n} k * 2^k = (n - 1) * 2^{n+1} + 2 for all integers n >= 1.",
]

def download_dflash2(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    base = "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main"
    for fn in ("config.json", "model.safetensors"):
        dst = dst_dir / fn
        if dst.exists() and dst.stat().st_size > 0: continue
        print(f"[DOWNLOAD] Fetching {fn} -> {dst}", flush=True)
        req = urllib.request.Request(f"{base}/{fn}", headers={"User-Agent": "amaterasu-dflash2-gate"})
        with urllib.request.urlopen(req, timeout=300) as r, dst.open("wb") as f:
            while True:
                buf = r.read(4 * 1024 * 1024)
                if not buf: break
                f.write(buf)
    sd = load_file(str(dst_dir / "model.safetensors"))
    bad = [k for k, v in sd.items() if not torch.isfinite(v.float()).all()]
    if bad: raise RuntimeError(f"Non-finite tensors in downloaded model: {bad}")
    print(f"[DOWNLOAD] Verified {len(sd)} tensors (0 NaN/Inf) in {dst_dir}", flush=True)

def build_gate_prompts() -> list[tuple[str, list[dict[str, str]], str | None]]:
    from eval_qwen4_ja_synergy import JP_PROBES
    items: list[tuple[str, list[dict[str, str]], str | None]] = []
    for p in JP_PROBES[:6]:
        items.append(("jp", [{"role": "system", "content": JP_SYSTEM}, {"role": "user", "content": p}], "off"))
    for p in CODE_PROBES: items.append(("code", [{"role": "user", "content": p}], "off"))
    for p in MATH_PROBES: items.append(("math", [{"role": "user", "content": p}], "off"))
    return items

class Qwen4AuxHarvester:
    def __init__(self, ama_path: Path, ple_path: Path | None, mtp_path: Path | None, aux_layers: list[int], max_ctx: int = 2048):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; build qwen4 first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        mtp_b = str(mtp_path).encode("utf-8") if (mtp_path and mtp_path.exists()) else b""
        ple_b = str(ple_path).encode("utf-8") if (ple_path and ple_path.exists()) else b""
        if not self.lib.qwen4_init_ex(str(ama_path).encode("utf-8"), ple_b, mtp_b, 4, int(max_ctx)):
            raise RuntimeError(f"qwen4_init_ex failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.has_mtp = bool(mtp_b)
        self.aux_layers = list(aux_layers)
        self.aux_arr = (ctypes.c_int32 * len(self.aux_layers))(*self.aux_layers)
    def generate_onpolicy(self, prompt_ids: list[int], max_gen: int, stop_ids: set[int]) -> list[int]:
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
    def extract_aux(self, full_ids: list[int], tstart: int):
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
        if rc != L: raise RuntimeError(f"qwen4_forward_aux_top16 failed rc={rc} vs L={L}")
        return aux_np, t16_i[:, 0]
    def close(self) -> None:
        try:
            self.lib.qwen4_shutdown()
        except Exception:
            pass

def run_harvest(args: argparse.Namespace) -> None:
    from qwen4_server import Qwen4ServingTokenizer
    cfg = json.loads((Path(args.dflash_dir) / "config.json").read_text(encoding="utf-8"))
    aux_layers = [int(x) for x in cfg["dflash_config"]["target_layer_ids"]]
    hf_dir = resolve_hf_dir(args.model_dir)
    tok = Qwen4ServingTokenizer(hf_dir)
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    stop_ids = {eos_id, tok.special_to_id.get("<|endoftext|>", eos_id), 248046, 248044}
    prompts = build_gate_prompts()
    harv = Qwen4AuxHarvester(
        Path(args.ama),
        Path(args.ple) if args.ple else None,
        Path(args.mtp) if args.mtp else None,
        aux_layers=aux_layers,
        max_ctx=args.max_ctx,
    )
    records = []
    t0 = time.perf_counter()
    try:
        for idx, (dom, msgs, eff) in enumerate(prompts, 1):
            p_ids = tok.render_chat_ids(msgs, reasoning_effort=eff)
            gen_ids = harv.generate_onpolicy(p_ids, args.max_gen, stop_ids)
            full_ids = p_ids + gen_ids
            tstart = len(p_ids) - 1
            aux_np, greedy_top1 = harv.extract_aux(full_ids, tstart)
            records.append({
                "domain": dom,
                "prompt_len": len(p_ids),
                "ids": torch.tensor(full_ids, dtype=torch.int32),
                "aux": torch.from_numpy(aux_np.view(np.float16).copy()),
                "dll_top1": torch.tensor(greedy_top1, dtype=torch.int32),
            })
            print(f"  [HARVEST {idx:2d}/{len(prompts)}] dom={dom:<4} prompt={len(p_ids):3d} gen={len(gen_ids):3d}", flush=True)
    finally:
        harv.close()
    samp = records[0]["aux"].float()
    rms = [round(float(samp[:, i, :].pow(2).mean().sqrt()), 4) for i in range(len(aux_layers))]
    print(f"[AUX SANITY] layers={aux_layers} rms={rms}", flush=True)
    cache_path = Path(args.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"aux_layers": aux_layers, "records": records}, cache_path)
    print(f"[HARVEST DONE] {len(records)} seqs saved -> {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)

class DFlash2Reference(nn.Module):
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
        self.sd = {k: v.to(device) for k, v in sd.items()}
    def project_context(self, aux_flat: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        w = self.sd
        ctx_h = rms_norm(F.linear(aux_flat.to(w["fc.weight"].dtype), w["fc.weight"]), w["hidden_norm.weight"], self.eps)
        pos_ctx = torch.arange(ctx_h.shape[0], device=ctx_h.device, dtype=torch.long)
        kv_layers = []
        for l in range(self.L):
            p = f"layers.{l}.self_attn"
            k = F.linear(ctx_h, w[f"{p}.k_proj.weight"]).view(-1, self.Hkv, self.D)
            k = rms_norm(k, w[f"{p}.k_norm.weight"], self.eps)
            k = apply_rope_neox(k, pos_ctx, self.rope_theta)
            v = F.linear(ctx_h, w[f"{p}.v_proj.weight"]).view(-1, self.Hkv, self.D)
            kv_layers.append((k, v))
        return ctx_h, kv_layers
    def forward_block(
        self,
        block_embeds: torch.Tensor,
        ctx_kv: list[tuple[torch.Tensor, torch.Tensor]],
        ctx_len: int,
        pos_blk: torch.Tensor,
        block_causal: bool = True,
    ) -> torch.Tensor:
        w = self.sd
        h = block_embeds
        b_len = h.shape[0]
        pos_ctx = torch.arange(ctx_len, device=h.device, dtype=torch.long)
        pos_all = torch.cat((pos_ctx, pos_blk), dim=0)
        pq = pos_blk.unsqueeze(1)
        pk = pos_all.unsqueeze(0)
        dist = pq - pk
        valid = (dist >= 0) & (dist < self.swa)
        if not block_causal:
            is_blk_k = torch.arange(ctx_len + b_len, device=h.device) >= ctx_len
            ctx_dist = pq - pos_ctx.unsqueeze(0)
            valid_ctx = (ctx_dist >= 0) & (ctx_dist < self.swa)
            valid = torch.cat((valid_ctx, torch.ones((b_len, b_len), device=h.device, dtype=torch.bool)), dim=1)
        attn_mask = torch.where(valid, 0.0, float("-inf")).to(h.dtype)
        rep = self.Hq // self.Hkv
        scale = 1.0 / math.sqrt(self.D)
        for l in range(self.L):
            lp = f"layers.{l}"
            residual = h
            h_n = rms_norm(h, w[f"{lp}.input_layernorm.weight"], self.eps)
            ac_delta = F.linear(h_n, w[f"{lp}.attention_conv.kernel_projection.weight"]).view(b_len, 2, self.taps, self.ng)
            h_c = grouped_conv_step(h_n, w[f"{lp}.attention_conv.base_kernel"][0], ac_delta[:, 0], self.block_size, self.group_size)
            q = F.linear(h_c, w[f"{lp}.self_attn.q_proj.weight"]).view(b_len, self.Hq, self.D)
            k = F.linear(h_c, w[f"{lp}.self_attn.k_proj.weight"]).view(b_len, self.Hkv, self.D)
            v = F.linear(h_c, w[f"{lp}.self_attn.v_proj.weight"]).view(b_len, self.Hkv, self.D)
            q = apply_rope_neox(rms_norm(q, w[f"{lp}.self_attn.q_norm.weight"], self.eps), pos_blk, self.rope_theta)
            k = apply_rope_neox(rms_norm(k, w[f"{lp}.self_attn.k_norm.weight"], self.eps), pos_blk, self.rope_theta)
            k_ctx_l, v_ctx_l = ctx_kv[l]
            k_all = torch.cat((k_ctx_l[:ctx_len], k), dim=0).repeat_interleave(rep, dim=1)
            v_all = torch.cat((v_ctx_l[:ctx_len], v), dim=0).repeat_interleave(rep, dim=1)
            scores = torch.bmm(q.transpose(0, 1).float(), k_all.permute(1, 2, 0).float()) * scale
            probs = torch.softmax(scores + attn_mask.float().unsqueeze(0), dim=-1).to(h.dtype)
            attn_out = torch.bmm(probs, v_all.transpose(0, 1)).transpose(0, 1).reshape(b_len, self.H)
            attn_out = F.linear(attn_out, w[f"{lp}.self_attn.o_proj.weight"])
            h = residual + grouped_conv_step(attn_out, w[f"{lp}.attention_conv.base_kernel"][1], ac_delta[:, 1], self.block_size, self.group_size)
            residual = h
            h_n2 = rms_norm(h, w[f"{lp}.post_attention_layernorm.weight"], self.eps)
            mc_delta = F.linear(h_n2, w[f"{lp}.mlp_conv.kernel_projection.weight"]).view(b_len, 2, self.taps, self.ng)
            h_m = grouped_conv_step(h_n2, w[f"{lp}.mlp_conv.base_kernel"][0], mc_delta[:, 0], self.block_size, self.group_size)
            gate = F.linear(h_m, w[f"{lp}.mlp.gate_proj.weight"])
            up = F.linear(h_m, w[f"{lp}.mlp.up_proj.weight"])
            mlp_out = F.linear(F.silu(gate) * up, w[f"{lp}.mlp.down_proj.weight"])
            h = residual + grouped_conv_step(mlp_out, w[f"{lp}.mlp_conv.base_kernel"][1], mc_delta[:, 1], self.block_size, self.group_size)
        return rms_norm(h, w["norm.weight"], self.eps)
    @torch.no_grad()
    def select_path_greedy(self, h_slots: torch.Tensor, lm_head_w: torch.Tensor, anchor_token_id: int) -> tuple[list[int], list[int]]:
        w = self.sd
        logits = F.linear(h_slots, lm_head_w).float()
        vals, cand_ids = torch.topk(logits, self.top_k, dim=-1)
        base_greedy = cand_ids[:, 0].tolist()
        h_proj = F.linear(h_slots, w["candidate_selector.hidden_projection.weight"])
        pred_ids = torch.cat((torch.full((1, self.top_k), int(anchor_token_id), device=cand_ids.device, dtype=torch.long), cand_ids[:-1]), dim=0)
        preds = w["candidate_selector.predecessor_codebook"][pred_ids]
        keys = w["candidate_selector.successor_codebook"][cand_ids]
        edge = torch.einsum("lpr,lcr->lpc", preds * h_proj.unsqueeze(1), keys).float()
        scores = vals.unsqueeze(1) + edge
        idx = int(scores[0, 0].argmax().item())
        sel_tokens = [int(cand_ids[0, idx].item())]
        for e in range(1, h_slots.shape[0]):
            idx = int(scores[e, idx].argmax().item())
            sel_tokens.append(int(cand_ids[e, idx].item()))
        return base_greedy, sel_tokens

def _test_alignment_variant(
    model: DFlash2Reference,
    rec: dict,
    embed_w: torch.Tensor,
    lm_head_w: torch.Tensor,
    ctx_off: int,
    slot_slice: str,
    block_causal: bool,
    n_pos: int = 32,
) -> tuple[float, float]:
    ids = rec["ids"].to(embed_w.device, dtype=torch.long)
    aux_flat = rec["aux"].to(embed_w.device).reshape(ids.shape[0], -1)
    _, kv_layers = model.project_context(aux_flat)
    p_len = int(rec["prompt_len"])
    mask_id = model.mask_token_id
    d1_base, d1_sel, tot = 0, 0, 0
    for anchor_idx in range(p_len, min(ids.shape[0] - 8, p_len + n_pos)):
        ctx_len = anchor_idx + ctx_off
        blk_ids = torch.full((8,), mask_id, device=embed_w.device, dtype=torch.long)
        blk_ids[0] = ids[anchor_idx]
        pos_blk = torch.arange(anchor_idx, anchor_idx + 8, device=embed_w.device, dtype=torch.long)
        h_out = model.forward_block(embed_w[blk_ids], kv_layers, ctx_len, pos_blk, block_causal=block_causal)
        h_slots = h_out[1:8] if slot_slice == "1:8" else h_out[0:7]
        b_toks, s_toks = model.select_path_greedy(h_slots, lm_head_w, int(ids[anchor_idx].item()))
        tgt = int(ids[anchor_idx + 1].item())
        d1_base += int(b_toks[0] == tgt)
        d1_sel += int(s_toks[0] == tgt)
        tot += 1
    return 100.0 * d1_base / max(1, tot), 100.0 * d1_sel / max(1, tot)

@torch.no_grad()
def run_eval(args: argparse.Namespace) -> None:
    from distill_qwen4_mtp import _load_hf_tensors
    cache_path = Path(args.cache)
    if not cache_path.exists(): raise FileNotFoundError(f"Missing harvest cache {cache_path}; run --phase harvest first.")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    records = cache["records"]
    cfg = json.loads((Path(args.dflash_dir) / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(Path(args.dflash_dir) / "model.safetensors"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_dir = resolve_hf_dir(args.model_dir)
    hf_t = _load_hf_tensors(hf_dir, args.lora, str(dev))
    embed_w = hf_t.pop("model.embed_tokens.weight").detach()
    lm_head_w = hf_t.pop("lm_head.weight").detach()
    del hf_t
    torch.cuda.empty_cache()
    model = DFlash2Reference(cfg, sd, dev)
    del sd
    code_rec = next((r for r in records if r["domain"] == "code"), records[0])
    print("[ALIGNMENT SANITY] Testing ctx boundary / slice / causal variants on first code sequence:", flush=True)
    variants = [(0, "1:8", True), (1, "1:8", True), (0, "1:8", False), (1, "1:8", False), (0, "0:7", True)]
    best_cfg = None
    best_score = -1.0
    for ctx_off, s_slice, b_causal in variants:
        b1, s1 = _test_alignment_variant(model, code_rec, embed_w, lm_head_w, ctx_off, s_slice, b_causal)
        print(f"  ctx_off={ctx_off} slice={s_slice} block_causal={str(b_causal):<5} -> base_d1={b1:5.1f}% | selector_d1={s1:5.1f}%", flush=True)
        if max(b1, s1) > best_score:
            best_score = max(b1, s1)
            best_cfg = (ctx_off, s_slice, b_causal)
    assert best_cfg is not None
    ctx_off, s_slice, b_causal = best_cfg
    print(f"[ALIGNMENT SELECTED] ctx_off={ctx_off}, slice={s_slice}, block_causal={b_causal} (code d1={best_score:.1f}%)", flush=True)
    by_dom: dict[str, dict] = {}
    for idx, rec in enumerate(records, 1):
        dom = rec["domain"]
        d = by_dom.setdefault(dom, {
            "seqs": 0,
            "base_steps": 0, "base_toks": 0, "base_hits": [0] * 7,
            "sel_steps": 0, "sel_toks": 0, "sel_hits": [0] * 7,
        })
        d["seqs"] += 1
        ids = rec["ids"].to(dev, dtype=torch.long)
        aux_flat = rec["aux"].to(dev).reshape(ids.shape[0], -1)
        _, kv_layers = model.project_context(aux_flat)
        p_len = int(rec["prompt_len"])
        mask_id = model.mask_token_id
        for mode in ("base", "sel"):
            pos = p_len
            while pos < ids.shape[0] - 1:
                ctx_len = pos + ctx_off
                blk_ids = torch.full((8,), mask_id, device=dev, dtype=torch.long)
                blk_ids[0] = ids[pos]
                pos_blk = torch.arange(pos, pos + 8, device=dev, dtype=torch.long)
                h_out = model.forward_block(embed_w[blk_ids], kv_layers, ctx_len, pos_blk, block_causal=b_causal)
                h_slots = h_out[1:8] if s_slice == "1:8" else h_out[0:7]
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
        if idx % 4 == 0 or idx == len(records): print(f"  [EVAL {idx:2d}/{len(records)}] dom={dom} done", flush=True)
    summary = {"alignment": {"ctx_off": ctx_off, "slice": s_slice, "block_causal": b_causal}, "domains": {}}
    all_b_steps = all_b_toks = all_s_steps = all_s_toks = 0
    all_b_hits = [0] * 7
    all_s_hits = [0] * 7
    print("\n=== DFLASH2 OFFLINE GATE SUMMARY (GREEDY WALK) ===", flush=True)
    for dom in ("jp", "code", "math"):
        if dom not in by_dom: continue
        d = by_dom[dom]
        al_b = d["base_toks"] / max(1, d["base_steps"])
        al_s = d["sel_toks"] / max(1, d["sel_steps"])
        pct_b = [round(100.0 * d["base_hits"][j] / max(1, d["base_steps"]), 1) for j in range(7)]
        pct_s = [round(100.0 * d["sel_hits"][j] / max(1, d["sel_steps"]), 1) for j in range(7)]
        summary["domains"][dom] = {
            "seqs": d["seqs"],
            "base_AL": round(al_b, 3), "base_steps": d["base_steps"], "base_slot_pct": pct_b,
            "sel_AL": round(al_s, 3), "sel_steps": d["sel_steps"], "sel_slot_pct": pct_s,
        }
        all_b_steps += d["base_steps"]; all_b_toks += d["base_toks"]
        all_s_steps += d["sel_steps"]; all_s_toks += d["sel_toks"]
        for j in range(7):
            all_b_hits[j] += d["base_hits"][j]
            all_s_hits[j] += d["sel_hits"][j]
        print(f"  [{dom.upper():<4}] Base AL={al_b:.3f} slot%={pct_b}", flush=True)
        print(f"         Sel  AL={al_s:.3f} slot%={pct_s}", flush=True)
    ov_b = all_b_toks / max(1, all_b_steps)
    ov_s = all_s_toks / max(1, all_s_steps)
    ov_pct_b = [round(100.0 * all_b_hits[j] / max(1, all_b_steps), 1) for j in range(7)]
    ov_pct_s = [round(100.0 * all_s_hits[j] / max(1, all_s_steps), 1) for j in range(7)]
    summary["overall"] = {
        "base_AL": round(ov_b, 3), "base_steps": all_b_steps, "base_slot_pct": ov_pct_b,
        "sel_AL": round(ov_s, 3), "sel_steps": all_s_steps, "sel_slot_pct": ov_pct_s,
    }
    print(f"  [ALL ] Base AL={ov_b:.3f} slot%={ov_pct_b}", flush=True)
    print(f"         Sel  AL={ov_s:.3f} slot%={ov_pct_s}", flush=True)
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[REPORT SAVED] -> {rep_path}", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser(description="RadixArk/DFlash2 Offline Gate on AMATERASU Qwen4-JA-LoRA")
    ap.add_argument("--phase", required=True, choices=("download", "harvest", "eval"))
    ap.add_argument("--dflash-dir", default=str(DFLASH2_DIR))
    ap.add_argument("--cache", default=str(DEFAULT_CACHE_PATH))
    ap.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-gen", type=int, default=192)
    args = ap.parse_args()
    if args.phase == "download": download_dflash2(Path(args.dflash_dir))
    elif args.phase == "harvest": run_harvest(args)
    else: run_eval(args)
if __name__ == "__main__": main()
