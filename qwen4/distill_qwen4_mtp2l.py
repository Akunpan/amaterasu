from __future__ import annotations
import argparse, ctypes, gc, json, math, os, random, struct, sys, time
from pathlib import Path
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import is_non_jis_cjk_piece as _is_non_jis_cjk_piece, load_ja_samples as _load_ja_samples, load_anchor_samples as _load_anchor_samples, rht_i4_ste as _rht_i4_ste, load_qwen4_dll
ROOT_DIR = Path(__file__).resolve().parent.parent
QWEN4_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
MODELS_DIR = WORKSPACE_DIR / "models"
USER_DATA_DIR = WORKSPACE_DIR / "userdata"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
DLL_PATH = WORKSPACE_DIR / "bin" / "amaterasu_qwen4.dll"
for p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if p not in sys.path: sys.path.insert(0, p)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

class Qwen4MtpFeatureDumper:
    def __init__(self, ama_path: Path, ple_path: Path | None, base_mtp_path: Path, kv_bits: int = 4, max_ctx: int = 2048):
        if not DLL_PATH.exists(): raise FileNotFoundError(f"Missing {DLL_PATH}; run qwen4/qwen4_portable.py build first.")
        self.lib = load_qwen4_dll(str(DLL_PATH))
        ok = self.lib.qwen4_init_ex(
            str(ama_path).encode("utf-8"),
            str(ple_path).encode("utf-8") if ple_path else b"",
            str(base_mtp_path).encode("utf-8"),
            int(kv_bits),
            int(max_ctx),
        )
        if not ok: raise RuntimeError(f"qwen4_init_ex failed for {ama_path}")
        info = (ctypes.c_int32 * 12)()
        self.lib.qwen4_get_info(info)
        self.H = int(info[0])
        self.V = int(info[2])
    def dump(self, tok_ids: list[int], target_start: int, rollout_stride: int, max_depth: int):
        import numpy as np
        n = len(tok_ids)
        max_out = max(64, n * 2)
        ids_np = np.asarray(tok_ids, dtype=np.int32)
        out_x = np.empty((max_out, self.H), dtype=np.float16)
        out_t16_ids = np.empty((max_out, 16), dtype=np.int32)
        out_t16_vals = np.empty((max_out, 16), dtype=np.float32)
        out_tgt = np.empty((max_out,), dtype=np.int32)
        out_depth = np.empty((max_out,), dtype=np.int32)
        got = self.lib.qwen4_dump_mtp_features(
            ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n,
            int(target_start),
            int(rollout_stride),
            int(max_depth),
            out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_t16_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_t16_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_depth.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_out,
        )
        if got <= 0: return None
        return (out_x[:got].copy(), out_t16_ids[:got].copy(), out_t16_vals[:got].copy(), out_tgt[:got].copy(), out_depth[:got].copy())
    def close(self) -> None:
        try:
            self.lib.qwen4_shutdown()
        except Exception:
            pass

def _load_merged_lm_head(hf_dir: Path, lora_spec: str | None, dev: str):
    import torch
    from safetensors import safe_open
    from qwen4_portable import _attach_lora_merger
    lm_loc: tuple[Path, str] | None = None
    for sf in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                nk = k.replace("model.language_model.", "model.")
                if nk.startswith("language_model."): nk = nk[15:]
                if nk == "lm_head.weight":
                    lm_loc = (sf, k)
                    break
        if lm_loc is not None: break
    if lm_loc is None: raise RuntimeError(f"lm_head.weight not found in {hf_dir}")
    def lt(_nk: str):
        sf_p, ok_k = lm_loc
        with safe_open(str(sf_p), framework="pt", device=dev) as f:
            return f.get_tensor(ok_k)
    lt, _ = _attach_lora_merger(lt, lora_spec, 1.0, dev)
    return lt("lm_head.weight").to(dev, dtype=torch.bfloat16)

def _save_mtp2l_ama(base_mtp: Path, out_mtp: Path, layer_tensors: dict, dev: str) -> None:
    import numpy as np
    import torch
    from qwen4_portable import _make_wa, align_up, make_rht_matrix, quant_rht_i4
    hfmt = "<8s10I5Q5I2f18IQ"
    rfmt = "<96sII4Q6Q"
    hsz = struct.calcsize(hfmt)
    rsz = struct.calcsize(rfmt)
    raw_hdr = base_mtp.read_bytes()[:hsz]
    hdr_vals = list(struct.unpack(hfmt, raw_hdr))
    num_base = int(hdr_vals[10])
    p_off_old = int(hdr_vals[14])
    base_recs = []
    with base_mtp.open("rb") as bf:
        for ti in range(num_base):
            bf.seek(hsz + ti * rsz)
            r = list(struct.unpack(rfmt, bf.read(rsz)))
            nm = r[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            if nm.startswith("mtp.e4l1."): continue
            bf.seek(p_off_old + r[7])
            db = bf.read(r[8])
            sb = b""
            if r[10] > 0:
                bf.seek(p_off_old + r[9])
                sb = bf.read(r[10])
            base_recs.append((nm, r[1], r[2], r[3:7], db, sb))
    H512 = make_rht_matrix(512, dev)
    H1024 = make_rht_matrix(1024, dev)
    new_recs = []
    for nm, t in layer_tensors.items():
        if t.ndim == 1:
            arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
            new_recs.append((nm, 0, 1, [int(t.shape[0]), 1, 1, 1], arr.tobytes(), b""))
        else:
            dt, sh, db, sb = quant_rht_i4(t.detach(), H512, H1024, dev)
            new_recs.append((nm, dt, len(sh), (sh + [1, 1, 1, 1])[:4], db, sb))
    all_items = base_recs + new_recs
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
        hdr_vals[4] = 2
        hdr_vals[10] = len(final_recs)
        hdr_vals[12] = v_off
        hdr_vals[14] = p_off
        hdr_vals[15] = tp
        out_f.seek(0)
        out_f.write(struct.pack(hfmt, *hdr_vals))
        for r in final_recs: out_f.write(struct.pack(rfmt, r[0].ljust(96, b"\x00"), r[1], r[2], *r[3], *r[4:]))
    print(f"[QWEN4 MTP-2L] Saved -> {out_mtp} ({tp / (1024**2):.1f} MB | tensors={len(final_recs)} | layers=2)")

def main() -> None:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from qwen4_portable import make_rht_matrix
    from qwen4_server import Qwen4ServingTokenizer
    ap = argparse.ArgumentParser(description="Distill Qwen4 MTP-2L (E4-2L) for JA LoRA with AngelSpec + QAT")
    ap.add_argument("--ama", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32.ama"))
    ap.add_argument("--ple", default=str(MODELS_DIR / "qwen4-35b-a3b-int4-gptq.amaple"))
    ap.add_argument("--base-mtp", default=str(MODELS_DIR / "qwen4-35b-a3b.amamtp"))
    ap.add_argument("--lora", default=str(USER_DATA_DIR / "qwen4_ja_lora_r32"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--ja-jsonl", default=str(USER_DATA_DIR / "jp_stream_prefill.jsonl"))
    ap.add_argument("--anchor-jsonl", default=str(USER_DATA_DIR / "calib_3dom_hv2.jsonl"))
    ap.add_argument("--shortlist", default=str(USER_DATA_DIR / "qwen4_shortlist_ja_lora_24k_i4.bin"))
    ap.add_argument("--out", default=str(MODELS_DIR / "qwen4-35b-a3b-ja-lora-r32-mtp2l.amamtp"))
    ap.add_argument("--i2", type=int, default=4096)
    ap.add_argument("--max-ja", type=int, default=700)
    ap.add_argument("--max-anchor", type=int, default=150)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--rollout-stride", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--s1-steps", type=int, default=600)
    ap.add_argument("--s2-steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--s1-lr", type=float, default=1.5e-3)
    ap.add_argument("--s2-lr", type=float, default=3.0e-4)
    ap.add_argument("--qat-frac", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.model_dir:
        snaps = [d for d in sorted((HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots").glob("*")) if (d / "config.json").exists()]
        if not snaps: raise FileNotFoundError("Pass --model-dir to Qwen4 HF snapshot")
        hf_dir = snaps[-1]
    else: hf_dir = Path(args.model_dir)
    tok = Qwen4ServingTokenizer(hf_dir)
    eos_id = tok.special_to_id.get("<|im_end|>", 248046)
    ja_rows = _load_ja_samples(Path(args.ja_jsonl), args.max_ja, args.seed)
    anc_rows = _load_anchor_samples(Path(args.anchor_jsonl), args.max_anchor, args.seed)
    print(f"[DATA] Loaded {len(ja_rows)} JA pairs + {len(anc_rows)} Code/Math anchors")
    t0 = time.perf_counter()
    dumper = Qwen4MtpFeatureDumper(
        Path(args.ama),
        Path(args.ple) if args.ple else None,
        Path(args.base_mtp),
        kv_bits=4,
        max_ctx=max(4096, args.max_seq_len + 64),
    )
    H, V = dumper.H, dumper.V
    xs, t16i, t16v, tgts, depths = [], [], [], [], []
    all_seqs: list[tuple[list[int], int]] = []
    for u, a in ja_rows:
        pref = tok.render_chat_ids([{"role": "user", "content": u}], enable_thinking=False)
        ans = tok.tokenize_segment(a, allow_special=False) + [eos_id]
        full = (pref + ans)[: args.max_seq_len]
        if len(full) > len(pref) + 4: all_seqs.append((full, max(1, len(pref) - 1)))
    for u, a in anc_rows:
        pref = tok.render_chat_ids([{"role": "user", "content": u}], enable_thinking=False)
        ans = tok.tokenize_segment(a, allow_special=False) + [eos_id]
        full = (pref + ans)[: args.max_seq_len]
        if len(full) > len(pref) + 4: all_seqs.append((full, max(1, len(pref) - 1)))
    rng = random.Random(args.seed)
    rng.shuffle(all_seqs)
    n_split = max(1, int(len(all_seqs) * 0.90))
    seq_splits = [("train", all_seqs[:n_split]), ("val", all_seqs[n_split:])]
    split_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sname, seq_list in seq_splits:
        xs.clear(); t16i.clear(); t16v.clear(); tgts.clear(); depths.clear()
        for idx, (ids, tstart) in enumerate(seq_list, 1):
            res = dumper.dump(ids, tstart, args.rollout_stride, args.max_depth)
            if res is None: continue
            rx, ri, rv, rt, rd = res
            xs.append(rx); t16i.append(ri); t16v.append(rv); tgts.append(rt); depths.append(rd)
            if sname == "train" and (idx % 100 == 0 or idx == len(seq_list)):
                print(f"  [DUMP-{sname}] {idx}/{len(seq_list)} ({sum(len(d) for d in depths):,} positions)")
        split_data[sname] = (
            np.concatenate(xs, axis=0),
            np.concatenate(t16i, axis=0),
            np.concatenate(t16v, axis=0),
            np.concatenate(tgts, axis=0),
            np.concatenate(depths, axis=0),
        )
    dumper.close()
    del dumper
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    tr_x, tr_i, tr_v, tr_y, tr_d = split_data["train"]
    va_x, va_i, va_v, va_y, va_d = split_data["val"]
    print(f"[STAGE1 DUMP DONE] {time.perf_counter()-t0:.1f}s | train={len(tr_d):,} | val={len(va_d):,}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    lm_w = _load_merged_lm_head(hf_dir, args.lora, dev)
    sl_path = Path(args.shortlist)
    sl_ids_t = None
    if sl_path.exists():
        raw_sl = sl_path.read_bytes()
        if len(raw_sl) >= 32 and raw_sl[:8] == b"E4SLI400":
            vs_sl = struct.unpack("<I", raw_sl[8:12])[0]
            sl_ids_t = torch.from_numpy(np.frombuffer(raw_sl, dtype=np.int32, count=vs_sl, offset=32).copy()).to(dev, dtype=torch.long)
    H1024 = make_rht_matrix(1024, dev)
    ks_h = torch.arange(H, device=dev, dtype=torch.int64)
    h_h = ((ks_h * 0x9E3779B1) & 0xFFFFFFFF) ^ (((ks_h * 0x9E3779B1) & 0xFFFFFFFF) >> 16)
    signs_h = torch.where((h_h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)
    ks_i = torch.arange(args.i2, device=dev, dtype=torch.int64)
    h_i = ((ks_i * 0x9E3779B1) & 0xFFFFFFFF) ^ (((ks_i * 0x9E3779B1) & 0xFFFFFFFF) >> 16)
    signs_i = torch.where((h_i & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)
    class MtpE4Layer1(nn.Module):
        def __init__(self, hidden: int, inter: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.norm_w = nn.Parameter(torch.ones(hidden, device=dev, dtype=torch.float32))
            self.gate_w = nn.Parameter(torch.empty(inter, hidden, device=dev, dtype=torch.float32))
            self.up_w = nn.Parameter(torch.empty(inter, hidden, device=dev, dtype=torch.float32))
            self.down_w = nn.Parameter(torch.zeros(hidden, inter, device=dev, dtype=torch.float32))
            self.res_gate = nn.Parameter(torch.ones(hidden, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.gate_w, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.up_w, a=math.sqrt(5))
        def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
            xf = x.float()
            inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            xn = xf * inv * self.norm_w
            gw = _rht_i4_ste(self.gate_w, H1024, signs_h, 1024) if qat else self.gate_w
            uw = _rht_i4_ste(self.up_w, H1024, signs_h, 1024) if qat else self.up_w
            dw = _rht_i4_ste(self.down_w, H1024, signs_i, 1024) if qat else self.down_w
            act = F.silu(F.linear(xn, gw)) * F.linear(xn, uw)
            delta = F.linear(act, dw)
            return xf * self.res_gate + delta
    layer1 = MtpE4Layer1(H, args.i2).to(dev)
    @torch.no_grad()
    def eval_holdout(tag: str, qat: bool = False) -> dict[int, float]:
        stats = {1: [0, 0, 0.0], 2: [0, 0, 0.0], 3: [0, 0, 0.0]}
        sl_hits, sl_tot = 0, 0
        bs = 256
        for i0 in range(0, len(va_d), bs):
            bx = torch.from_numpy(va_x[i0 : i0 + bs]).to(dev)
            bi = torch.from_numpy(va_i[i0 : i0 + bs]).to(dev, dtype=torch.long)
            bv = torch.from_numpy(va_v[i0 : i0 + bs]).to(dev)
            bi0 = bi[:, 0]
            bd = va_d[i0 : i0 + bs]
            hx = layer1(bx, qat=qat).to(torch.bfloat16)
            logits = F.linear(hx, lm_w).float()
            pred = logits.argmax(dim=-1)
            eq = (pred == bi0).cpu().numpy()
            p06 = F.softmax(bv / 0.6, dim=-1)
            q06 = F.softmax(logits / 0.6, dim=-1).gather(1, bi)
            a06 = torch.minimum(p06, q06).sum(dim=-1).cpu().numpy()
            if sl_ids_t is not None:
                sl_pred = sl_ids_t[logits[:, sl_ids_t].argmax(dim=-1)]
                sl_hits += int((sl_pred == bi0).sum().item())
                sl_tot += len(bd)
            for k in range(len(bd)):
                d = int(bd[k])
                if d in stats:
                    stats[d][0] += int(eq[k])
                    stats[d][1] += 1
                    stats[d][2] += float(a06[k])
        acc = {d: (100.0 * c / max(1, t)) for d, (c, t, _) in stats.items()}
        a06_m = {d: (a / max(1, t)) for d, (_, t, a) in stats.items()}
        sl_str = f" | sl={100.0*sl_hits/max(1,sl_tot):.2f}%" if sl_tot > 0 else ""
        print(f"  [EVAL {tag}] d1={acc[1]:.2f}% d2={acc[2]:.2f}% d3={acc[3]:.2f}%{sl_str} | acc06=({a06_m[1]:.3f}, {a06_m[2]:.3f}, {a06_m[3]:.3f})")
        return acc
    eval_holdout("STEP0-BASE", qat=False)
    depth_w_map = torch.tensor([1.0, 1.0, 0.85, 0.70], device=dev, dtype=torch.float32)
    np_rng = np.random.default_rng(args.seed)
    n_tr = len(tr_d)
    opt = torch.optim.AdamW(layer1.parameters(), lr=args.s1_lr, weight_decay=1e-4)
    for step in range(1, args.s1_steps + 1):
        opt.zero_grad(set_to_none=True)
        lr_c = args.s1_lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, args.s1_steps)))
        for pg in opt.param_groups: pg["lr"] = lr_c
        idx = np_rng.integers(0, n_tr, size=min(args.batch, n_tr))
        bx = torch.from_numpy(tr_x[idx]).to(dev)
        bi = torch.from_numpy(tr_i[idx]).to(dev, dtype=torch.long)
        bv = torch.from_numpy(tr_v[idx]).to(dev)
        bd = torch.from_numpy(tr_d[idx]).to(dev, dtype=torch.long).clamp(1, 3)
        bw = depth_w_map[bd]
        hx = layer1(bx, qat=False).to(torch.bfloat16)
        logits = F.linear(hx, lm_w).float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_p = logits - lse
        t_prob = F.softmax(bv, dim=-1)
        t_logp = F.log_softmax(bv, dim=-1)
        gathered_logp = log_p.gather(1, bi)
        kl = (t_prob * (t_logp - gathered_logp)).sum(dim=-1)
        ce = -gathered_logp[:, 0]
        loss = (bw * (0.75 * kl + 0.25 * ce)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer1.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 150 == 0 or step == args.s1_steps:
            print(f"  [S1-DPACE {step:3d}/{args.s1_steps}] lr={lr_c:.2e} loss={loss.item():.4f} kl={kl.mean().item():.4f}")
    eval_holdout("AFTER-S1", qat=False)
    opt2 = torch.optim.AdamW(layer1.parameters(), lr=args.s2_lr, weight_decay=1e-4)
    qat_start = int(args.s2_steps * (1.0 - args.qat_frac))
    for step in range(1, args.s2_steps + 1):
        opt2.zero_grad(set_to_none=True)
        lr_c = args.s2_lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, args.s2_steps)))
        for pg in opt2.param_groups: pg["lr"] = lr_c
        use_qat = step >= qat_start
        idx = np_rng.integers(0, n_tr, size=min(args.batch, n_tr))
        bx = torch.from_numpy(tr_x[idx]).to(dev)
        bi = torch.from_numpy(tr_i[idx]).to(dev, dtype=torch.long)
        bv = torch.from_numpy(tr_v[idx]).to(dev)
        bd = torch.from_numpy(tr_d[idx]).to(dev, dtype=torch.long).clamp(1, 3)
        bw = depth_w_map[bd]
        hx = layer1(bx, qat=use_qat).to(torch.bfloat16)
        logits = F.linear(hx, lm_w).float()
        lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        log_p = logits - lse
        t_prob = F.softmax(bv, dim=-1)
        t_logp = F.log_softmax(bv, dim=-1)
        g_logp = log_p.gather(1, bi)
        kl = (t_prob * (t_logp - g_logp)).sum(dim=-1)
        ce = -g_logp[:, 0]
        p06 = F.softmax(bv / 0.6, dim=-1)
        q06 = F.softmax(logits / 0.6, dim=-1).gather(1, bi)
        tv_06 = 1.0 - torch.minimum(p06, q06).sum(dim=-1)
        loss = (bw * (0.45 * tv_06 + 0.45 * kl + 0.10 * ce)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer1.parameters(), 1.0)
        opt2.step()
        if step == 1 or step % 100 == 0 or step == args.s2_steps:
            print(f"  [S2-TV06 {step:3d}/{args.s2_steps}] qat={int(use_qat)} loss={loss.item():.4f} tv06={tv_06.mean().item():.4f}")
    eval_holdout("FINAL-FP32", qat=False)
    eval_holdout("FINAL-QAT", qat=True)
    del lm_w
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    layer_tensors = {
        "mtp.e4l1.norm.weight": layer1.norm_w.detach(),
        "mtp.e4l1.gate_proj.weight": layer1.gate_w.detach(),
        "mtp.e4l1.up_proj.weight": layer1.up_w.detach(),
        "mtp.e4l1.down_proj.weight": layer1.down_w.detach(),
        "mtp.e4l1.res_gate.weight": layer1.res_gate.detach(),
    }
    _save_mtp2l_ama(Path(args.base_mtp), Path(args.out), layer_tensors, dev)
if __name__ == "__main__": main()
