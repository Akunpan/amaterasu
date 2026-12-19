# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, hashlib, json, re, shutil, struct, subprocess, sys, time
from pathlib import Path
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
CORE_DIR = QWEN4_DIR / "core"
WORKSPACE_DIR = ROOT_DIR / "workspace"
OBJ_DIR = WORKSPACE_DIR / "obj" / "qwen4"
BIN_DIR = WORKSPACE_DIR / "bin"
MODELS_DIR = WORKSPACE_DIR / "models"
HF_CACHE_DIR = WORKSPACE_DIR / "hf_cache"
import os as _os  # noqa: E402
_os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if str(ROOT_DIR) not in sys.path: sys.path.insert(0, str(ROOT_DIR))
from amaterasu_portable import (  # noqa: E402
    _bpe_bd,
    _fp8_quant,
    align_up,
    find_ninja,
    find_nvcc,
    find_vcvars64,
)

def make_rht_matrix(block_size: int, device: str):
    import torch
    steps = {512: 9, 1024: 10}[block_size]
    base = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=torch.float32)
    H = base
    for _ in range(steps - 1): H = torch.kron(H, base)
    return H * (float(block_size) ** -0.5)

def apply_rht_to_weight(wf, H_mat, block_size: int):
    import torch
    N, K = wf.shape
    ks = torch.arange(K, device=wf.device, dtype=torch.int64)
    h = (ks * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    signs = torch.where((h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)
    return ((wf * signs).view(N, K // block_size, block_size) @ H_mat).view(N, K)

def quant_rht_i4(t, H512, H1024, dev: str):
    import numpy as np
    import torch
    sh = list(t.shape)
    assert len(sh) in (2, 3), f"Expected 2D or 3D tensor for RHT-INT4, got {sh}"
    t2 = t.reshape(-1, sh[-1]).contiguous()
    N, K = t2.shape
    if K % 1024 == 0: B, Hm = 1024, H1024
    elif K % 512 == 0: B, Hm = 512, H512
    else: raise ValueError(f"K={K} must be divisible by 512 or 1024 for RHT-INT4")
    shf = torch.arange(0, 32, 8, device=dev, dtype=torch.int32)
    p_parts, s_parts = [], []
    for r0 in range(0, N, 16384):
        tr = t2[r0 : r0 + 16384].to(dev, torch.float32)
        nr = tr.shape[0]
        wg = apply_rht_to_weight(tr, Hm, B).view(nr, K // 64, 64)
        am = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        del tr
        be = torch.full((nr, K // 64, 1), float("inf"), device=dev, dtype=torch.float32)
        bs = am / 7.0
        for r in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
            cs = (am * r) / 7.0
            err = ((wg - torch.round(wg / cs).clamp(-8, 7) * cs) ** 2).sum(dim=-1, keepdim=True)
            b = err < be
            be, bs = torch.where(b, err, be), torch.where(b, cs, bs)
        sc16 = bs.to(torch.float16)
        q = (torch.round(wg / sc16.to(torch.float32)).clamp(-8, 7).to(torch.int32) + 8).view(nr, K // 8, 8)
        del wg, am, be, bs, err, b
        pu32 = (
            torch.sum(q[..., 0::2] << shf, dim=-1, dtype=torch.int32)
            | torch.sum(q[..., 1::2] << (shf + 4), dim=-1, dtype=torch.int32)
        ).to(torch.uint32).contiguous()
        p_parts.append(pu32.cpu().numpy())
        s_parts.append(sc16.squeeze(-1).contiguous().cpu().numpy())
        del q, pu32, sc16
    return 4, sh, np.concatenate(p_parts, axis=0).tobytes(), np.concatenate(s_parts, axis=0).tobytes()

def quant_g64_i4(t, dev: str):
    import numpy as np
    import torch
    sh = list(t.shape)
    t2 = t.reshape(-1, sh[-1]).contiguous()
    nr, K = t2.shape
    shf = torch.arange(0, 32, 8, device=dev, dtype=torch.int32)
    wg = t2.to(dev, torch.float32).view(nr, K // 64, 64)
    am = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    be = torch.full((nr, K // 64, 1), float("inf"), device=dev, dtype=torch.float32)
    bs = am / 7.0
    for r in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
        cs = (am * r) / 7.0
        err = ((wg - torch.round(wg / cs).clamp(-8, 7) * cs) ** 2).sum(dim=-1, keepdim=True)
        b = err < be
        be, bs = torch.where(b, err, be), torch.where(b, cs, bs)
    sc16 = bs.to(torch.float16)
    q = (torch.round(wg / sc16.to(torch.float32)).clamp(-8, 7).to(torch.int32) + 8).view(nr, K // 8, 8)
    pu32 = (
        torch.sum(q[..., 0::2] << shf, dim=-1, dtype=torch.int32)
        | torch.sum(q[..., 1::2] << (shf + 4), dim=-1, dtype=torch.int32)
    ).to(torch.uint32).contiguous()
    return 5, sh, pu32.cpu().numpy().tobytes(), sc16.squeeze(-1).contiguous().cpu().numpy().tobytes()

def quant_fp8_nd(t):
    import torch
    sh = list(t.shape)
    t2 = t.reshape(-1, sh[-1]).contiguous()
    db, sb = _fp8_quant(t2)
    return 1, sh, db, sb

def _nonmoe_match(low: str, nonmoe_int4: str) -> bool:
    if nonmoe_int4 == "none": return False
    is_gdn = ("linear_attn.in_proj_qkvz" in low) or ("linear_attn.out_proj" in low)
    is_sh = ("mlp.shared_expert." in low) and any(x in low for x in ("gate_proj", "up_proj", "down_proj"))
    is_lm = "lm_head.weight" in low
    is_qsa = ("self_attn.qkv_proj" in low) or ("self_attn.o_proj" in low)
    is_gr = ("input_mix_weight_down" in low) or ("input_mix_weight_up" in low) or ("indexer.index_qk_proj" in low)
    if nonmoe_int4 == "gdn_mid":
        if not is_gdn: return False
        m_l = re.search(r"model\.layers\.(\d+)\.", low)
        return (m_l is not None) and (int(m_l.group(1)) not in (0, 1, 2, 4, 34, 36, 37, 38))
    if nonmoe_int4 == "gdn_sh": return is_gdn or is_sh
    if nonmoe_int4 == "gdn_lm": return is_gdn or is_lm
    if nonmoe_int4 == "gdn_qsa_lm": return is_gdn or is_qsa or is_lm
    if nonmoe_int4 == "gdn_sh_lm": return is_gdn or is_sh or is_lm
    if nonmoe_int4 == "all": return is_gdn or is_sh or is_lm or is_qsa
    if nonmoe_int4 == "all_gr": return is_gdn or is_sh or is_lm or is_qsa or is_gr
    return False

def quant_qwen4_tensor(t, name: str, profile: str, H512, H1024, dev: str, fp8_layers: set[int] | None = None, fp16_layers: set[int] | None = None, tier0_fp16: bool = False, lmhead_fp16: bool = False, nonmoe_int4: str = "none", router_fp8: bool = False):
    import numpy as np
    import torch
    low = name.lower()
    if t.dtype == torch.int64 or any(k in low for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")):
        arr = t.detach().cpu().to(torch.int64).contiguous().numpy()
        return 9, list(t.shape), arr.tobytes(), b""
    if "conv1d.weight" in low and t.ndim == 3 and t.shape[1] == 1: t = t.squeeze(1).contiguous()
    sh = list(t.shape)
    if "a_log" in low: return 3, sh, t.to(torch.float32).contiguous().cpu().numpy().tobytes(), b""
    if profile == "fp16": return 0, sh, t.to(torch.float16).contiguous().cpu().numpy().tobytes(), b""
    keep_fp16_kw = ["norm", "bias", "conv1d", "dt_bias", "in_proj_ab", "shared_expert_gate", "block_inject_weight", "embed_tokens"]
    if not router_fp8: keep_fp16_kw.append("mlp.gate.weight")
    if len(sh) < 2 or any(k in low for k in keep_fp16_kw) or (sh[-1] % 16 != 0):
        return 0, sh, t.to(torch.float16).contiguous().cpu().numpy().tobytes(), b""
    if profile == "fp8": return quant_fp8_nd(t)
    if "mlp.experts." in low and (sh[-1] % 512 == 0):
        m_l = re.search(r"model\.layers\.(\d+)\.", low)
        li_m = int(m_l.group(1)) if m_l else -1
        if fp16_layers and li_m in fp16_layers:
            return 0, sh, t.to(torch.float16).contiguous().cpu().numpy().tobytes(), b""
        if fp8_layers and li_m in fp8_layers:
            return quant_fp8_nd(t)
        return quant_rht_i4(t, H512, H1024, dev)
    if _nonmoe_match(low, nonmoe_int4):
        if sh[-1] % 512 == 0: return quant_rht_i4(t, H512, H1024, dev)
        if sh[-1] % 64 == 0: return quant_g64_i4(t, dev)
    if tier0_fp16 or (lmhead_fp16 and "lm_head" in low):
        return 0, sh, t.to(torch.float16).contiguous().cpu().numpy().tobytes(), b""
    return quant_fp8_nd(t)

def _make_wa(out_f, p_off: int):
    cur = [p_off]
    def wa(b: bytes):
        if not b: return 0, 0
        pad = align_up(cur[0], 128) - cur[0]
        if pad:
            out_f.write(b"\x00" * pad)
            cur[0] += pad
        off = cur[0] - p_off
        out_f.write(b)
        cur[0] += len(b)
        return off, len(b)
    return wa, cur

def cmd_build(args):
    for d in (WORKSPACE_DIR, OBJ_DIR, BIN_DIR, MODELS_DIR, HF_CACHE_DIR): d.mkdir(parents=True, exist_ok=True)
    if not CORE_DIR.exists(): sys.exit(f"Missing qwen4 core dir: {CORE_DIR}")
    if getattr(args, "clean", False) and OBJ_DIR.exists():
        shutil.rmtree(OBJ_DIR, ignore_errors=True)
        OBJ_DIR.mkdir(parents=True, exist_ok=True)
    vc, nv, nj = find_vcvars64(), find_nvcc(), find_ninja()
    if not vc: sys.exit("vcvars64.bat not found")
    cuda_root = Path(nv).resolve().parent.parent
    cuda_inc = cuda_root / "include"
    cuda_lib = cuda_root / "lib" / "x64"
    exe = BIN_DIR / "amaterasu_qwen4.exe"
    dll = BIN_DIR / "amaterasu_qwen4.dll"
    exe_only = bool(getattr(args, "exe_only", False))
    def nesc(p: Path) -> str:
        return str(p).replace("\\", "/").replace(":", "$:")
    core_hdrs = [CORE_DIR / "common.cuh", CORE_DIR / "kernels_gemm.h"]
    eng_hdrs = core_hdrs + [CORE_DIR / "engine.h", CORE_DIR / "json_mini.hpp", CORE_DIR / "loop_watch.hpp", CORE_DIR / "nvapi_p2.hpp"]
    cu_units = [
        ("kernels_quant", CORE_DIR / "kernels_quant.cu", core_hdrs),
        ("engine_bb", CORE_DIR / "engine_bb.cu", eng_hdrs + [CORE_DIR / "kernels_qwen4.cuh", CORE_DIR / "kernels_df2.cuh", CORE_DIR / "kernels_loop_qwen4.cuh", CORE_DIR / "sam_worker.hpp"]),
    ]
    cpp_units = [
        ("engine_io", CORE_DIR / "engine_io.cpp", eng_hdrs),
        ("main_cli", CORE_DIR / "main_cli.cpp", eng_hdrs),
        ("dll_api", CORE_DIR / "dll_api.cpp", eng_hdrs),
    ]
    ninja_lines = [
        f"nvcc = {nv}",
        f"nj_core = {str(CORE_DIR)}",
        f"cuda_inc = {str(cuda_inc)}",
        f"cuda_lib = {str(cuda_lib)}",
        "rule nvcc_obj",
        '  command = "$nvcc" -O3 -arch=sm_89 -std=c++20 -Xptxas=-v -Xcompiler="/O2 /Oi /utf-8 /MT" -I"$nj_core" -c "$in" -o "$out"',
        "  description = NVCC $out",
        "rule cl_obj",
        '  command = cl /nologo /O2 /Oi /utf-8 /MT /std:c++20 /EHsc /I"$nj_core" /I"$cuda_inc" /c "$in" /Fo"$out"',
        "  description = CL $out",
        "rule link_bin",
        '  command = link /nologo /OUT:"$out" $flags $in /LIBPATH:"$cuda_lib" cudart_static.lib ws2_32.lib advapi32.lib',
        "  description = LINK $out",
    ]
    shared_objs = []
    for nm, src, deps in cu_units:
        obj = OBJ_DIR / f"{nm}.obj"
        shared_objs.append(nesc(obj))
        ninja_lines.append(f"build {nesc(obj)}: nvcc_obj {nesc(src)} | {' '.join(nesc(d) for d in deps)}")
    obj_map = {}
    for nm, src, deps in cpp_units:
        obj = OBJ_DIR / f"{nm}.obj"
        obj_map[nm] = nesc(obj)
        if nm not in ("main_cli", "dll_api"): shared_objs.append(nesc(obj))
        ninja_lines.append(f"build {nesc(obj)}: cl_obj {nesc(src)} | {' '.join(nesc(d) for d in deps)}")
    exe_objs = " ".join(shared_objs + [obj_map["main_cli"]])
    dll_objs = " ".join(shared_objs + [obj_map["dll_api"]])
    ninja_lines.append(f"build {nesc(exe)}: link_bin {exe_objs}\n  flags =")
    targets = [nesc(exe)]
    if not exe_only:
        imp = str(OBJ_DIR / "amaterasu_qwen4_dll.lib").replace("\\", "/")
        ninja_lines.append(f'build {nesc(dll)}: link_bin {dll_objs} | {nesc(exe)}\n  flags = /DLL /IMPLIB:"{imp}"')
        targets.append(nesc(dll))
    ninja_lines.append(f"default {' '.join(targets)}")
    nf = OBJ_DIR / "build.ninja"
    nf.write_text("\n".join(ninja_lines) + "\n", encoding="utf-8")
    bat = OBJ_DIR / "run_ninja.bat"
    bat.write_text(f'@echo off\ncall "{vc}" >nul\n"{nj}" -f "{nf}"\n', encoding="utf-8")
    t0 = time.perf_counter()
    print(f"[QWEN4 BUILD] ({'exe-only' if exe_only else 'exe + dll'} | Ninja)...")
    rc = subprocess.run(["cmd.exe", "/c", str(bat)]).returncode
    dt = time.perf_counter() - t0
    if rc != 0: sys.exit(f"[QWEN4 BUILD] Failed (rc={rc})")
    print(f"[QWEN4 BUILD] Success ({dt:.1f}s) -> {exe}")

def _norm_key(k: str) -> str:
    nk = k.replace("model.language_model.", "model.")
    return nk[15:] if nk.startswith("language_model.") else nk

def _norm_lora_spec(lora: str | None) -> str | None:
    if not lora or str(lora).strip().lower() in ("", "none", "null"): return None
    return str(lora).strip()

def _resolve_lora_path(lora_spec: str) -> Path:
    p = Path(lora_spec)
    if p.exists(): return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=lora_spec, cache_dir=str(HF_CACHE_DIR / "hub")))

def _compute_lora_fingerprint(sf_files: list[Path], acfg_bytes: bytes) -> str:
    h = hashlib.md5()
    h.update(acfg_bytes)
    for sf in sf_files:
        st = sf.stat()
        h.update(sf.name.encode("utf-8"))
        h.update(struct.pack("<Q", int(st.st_size)))
        if st.st_size <= 512 * 1024 * 1024:
            with open(sf, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk: break
                    h.update(chunk)
        else:
            with open(sf, "rb") as f:
                hdr_len_b = f.read(8)
                h.update(hdr_len_b)
                if len(hdr_len_b) == 8:
                    hdr_len = struct.unpack("<Q", hdr_len_b)[0]
                    h.update(f.read(min(int(hdr_len), 16 * 1024 * 1024)))
                f.seek(0)
                h.update(f.read(65536))
                if st.st_size > 65536:
                    f.seek(max(0, st.st_size - 65536))
                    h.update(f.read(65536))
    return h.hexdigest()

def _load_lora_meta(ld: Path, default_r: int = 32, weight_suffix: bool = True):
    from safetensors import safe_open
    acfg_p = (ld / "adapter_config.json") if ld.is_dir() else (ld.parent / "adapter_config.json")
    if acfg_p.exists():
        acfg_bytes = acfg_p.read_bytes()
        acfg = json.loads(acfg_bytes.decode("utf-8"))
    else:
        acfg_bytes = b""
        acfg = {}
    r_def = float(acfg.get("r", default_r))
    a_def = float(acfg.get("lora_alpha", r_def))
    rsl = bool(acfg.get("use_rslora", False))
    rpat = acfg.get("rank_pattern", {}) or {}
    apat = acfg.get("alpha_pattern", {}) or {}
    sf_files = [ld] if ld.is_file() else sorted(ld.glob("*.safetensors"))
    if not sf_files: raise FileNotFoundError(f"No .safetensors files found in LoRA path: {ld}")
    pairs: dict[str, dict[str, tuple[Path, str]]] = {}
    saves: dict[str, tuple[Path, str]] = {}
    for sf in sf_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".lora_A." in k or k.endswith(".lora_A"): ab, b = "A", k.rsplit(".lora_A", 1)[0]
                elif ".lora_B." in k or k.endswith(".lora_B"): ab, b = "B", k.rsplit(".lora_B", 1)[0]
                elif ".modules_to_save." in k and k.endswith(".weight"):
                    b = k
                    if b.startswith("base_model.model."): b = b[17:]
                    b = _norm_key(b)
                    b = re.sub(r"\.modules_to_save(?:\.[^.]+)?(?=\.weight$)", "", b)
                    saves[b] = (sf, k)
                    continue
                else: continue
                if b.startswith("base_model.model."): b = b[17:]
                b = _norm_key(b)
                t_key = b + (".weight" if weight_suffix and not b.endswith(".weight") else "")
                pairs.setdefault(t_key, {})[ab] = (sf, k)
    exp_pat = re.compile(r"^((?:model|mtp)\.layers\.\d+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    expert_pairs: dict[str, list[tuple[int, str, dict[str, tuple[Path, str]], str]]] = {}
    for nk, pr in pairs.items():
        if "A" not in pr or "B" not in pr: continue
        m = exp_pat.match(nk)
        if m:
            px, ei, part = m.group(1), int(m.group(2)), m.group(3)
            fused_key = f"{px}.down_proj" if part == "down_proj" else f"{px}.gate_up_proj"
            expert_pairs.setdefault(fused_key, []).append((ei, part, pr, nk))
    def gpat(pat: dict, nk: str, dv: float) -> float:
        b = nk[:-7] if nk.endswith(".weight") else nk
        return next((float(pv) for pk, pv in pat.items() if b == pk or b.endswith("." + pk)), dv)
    fp = _compute_lora_fingerprint(sf_files, acfg_bytes)
    return pairs, saves, expert_pairs, r_def, a_def, rsl, rpat, apat, gpat, fp

def _attach_lora_merger(lt, lora_spec: str | None, lora_scale: float, dev: str):
    spec = _norm_lora_spec(lora_spec)
    if spec is None: return lt, None
    import torch
    from safetensors import safe_open
    ld = _resolve_lora_path(spec)
    pairs, saves, expert_pairs, r_def, a_def, rsl, rpat, apat, gpat, fp = _load_lora_meta(ld, 32, True)
    valid_pairs = {k: pr for k, pr in pairs.items() if "A" in pr and "B" in pr}
    used_targets: set[str] = set()
    def _load_ab_scale(nk: str, pr: dict[str, tuple[Path, str]], tdev: str):
        with safe_open(str(pr["A"][0]), framework="pt", device=tdev) as fA:
            A = fA.get_tensor(pr["A"][1]).to(torch.float32)
        with safe_open(str(pr["B"][0]), framework="pt", device=tdev) as fB:
            B = fB.get_tensor(pr["B"][1]).to(torch.float32)
        rv = gpat(rpat, nk, r_def)
        av = gpat(apat, nk, a_def)
        sc = float(lora_scale) * (av / (rv ** 0.5 if rsl else rv))
        return A, B, sc
    def _apply_2d_lora(t, nk: str, pr: dict[str, tuple[Path, str]]):
        tdev = str(t.device)
        A, B, sc = _load_ab_scale(nk, pr, tdev)
        if t.ndim != 2 or A.ndim != 2 or B.ndim != 2 or B.shape[0] != t.shape[0] or A.shape[1] != t.shape[1]:
            raise ValueError(f"[LoRA] Shape mismatch for {nk}: base={tuple(t.shape)} B={tuple(B.shape)} A={tuple(A.shape)}")
        out = (t.to(torch.float32) + sc * (B @ A)).to(t.dtype)
        del A, B
        return out
    def merge_tensor(nk: str, t):
        t_out = t
        if nk in saves:
            sf_s, ok_s = saves[nk]
            with safe_open(str(sf_s), framework="pt", device=str(t_out.device)) as fS:
                s = fS.get_tensor(ok_s)
            if abs(float(lora_scale) - 1.0) < 1e-6: t_out = s.to(t_out.dtype)
            else:
                t_out = (t_out.to(torch.float32) + float(lora_scale) * (s.to(torch.float32) - t_out.to(torch.float32))).to(t_out.dtype)
            del s
            used_targets.add(nk)
        lk = nk if nk in valid_pairs else ((nk + ".weight") if (not nk.endswith(".weight") and (nk + ".weight") in valid_pairs) else None)
        if lk is not None:
            t_out = _apply_2d_lora(t_out, lk, valid_pairs[lk])
            used_targets.add(lk)
        if nk in expert_pairs:
            t_out = t_out.clone()
            tdev = str(t_out.device)
            for ei, part, pr, orig_k in expert_pairs[nk]:
                A, B, sc = _load_ab_scale(orig_k, pr, tdev)
                delta = sc * (B @ A)
                if part == "gate_proj":
                    half = t_out.shape[1] // 2
                    t_out[ei, :half] = (t_out[ei, :half].to(torch.float32) + delta).to(t_out.dtype)
                elif part == "up_proj":
                    half = t_out.shape[1] // 2
                    t_out[ei, half:] = (t_out[ei, half:].to(torch.float32) + delta).to(t_out.dtype)
                else: t_out[ei] = (t_out[ei].to(torch.float32) + delta).to(t_out.dtype)
                del A, B, delta
                used_targets.add(orig_k)
        return t_out
    def lt_merged(nk: str):
        return merge_tensor(nk, lt(nk))
    lora_info = {
        "lora": spec,
        "lora_dir": str(ld.resolve()),
        "lora_scale": float(lora_scale),
        "lora_fingerprint": fp,
        "n_lora": len(valid_pairs),
        "n_modules_to_save": len(saves),
        "r": r_def,
        "lora_alpha": a_def,
        "use_rslora": rsl,
        "used_targets": used_targets,
        "all_targets": set(valid_pairs.keys()) | set(saves.keys()),
        "merge_tensor": merge_tensor,
    }
    print(
        f"[LoRA] Loaded {len(valid_pairs)} adapter pairs (+{len(saves)} modules_to_save) from {spec} "
        f"(r={r_def:g}, alpha={a_def:g}, rslora={rsl}, scale={float(lora_scale):g}, fp={fp[:12]})"
    )
    return lt_merged, lora_info

def _verify_gptq_meta(gptq_dir: Path, lora_info: dict | None, *, require_meta_on_base: bool = False, nonmoe_int4: str = "none"):
    meta_p = gptq_dir / "meta.json"
    arg_lora = lora_info["lora"] if lora_info else None
    arg_sc = float(lora_info["lora_scale"]) if lora_info else 1.0
    arg_fp = lora_info["lora_fingerprint"] if lora_info else None
    if not meta_p.exists():
        non_moe_lora_only = (
            lora_info is not None
            and nonmoe_int4 in ("none", "gdn_mid")
            and all(("mlp.experts." not in k and "linear_attn." not in k) for k in lora_info.get("all_targets", ()))
        )
        if non_moe_lora_only:
            print(f"[GPTQ-CACHE WARN] Missing meta.json in {gptq_dir}, but --nonmoe-int4 none and LoRA has 0 mlp.experts targets; proceeding with FP32 LoRA merge on non-MoE.")
            return
        if arg_lora is not None or require_meta_on_base:
            sys.exit(f"[GPTQ-CACHE] Missing meta.json in {gptq_dir}; regenerate with qwen4/qwen4_gptq.py to guarantee LoRA parity.")
        print(f"[GPTQ-CACHE WARN] Missing meta.json in {gptq_dir} (legacy base-only cache assumed; regenerate with qwen4_gptq.py to tag).")
        return
    gm = json.loads(meta_p.read_text(encoding="utf-8"))
    gm_lora = _norm_lora_spec(gm.get("lora"))
    gm_sc = float(gm.get("lora_scale", 1.0)) if gm_lora else 1.0
    gm_fp = gm.get("lora_fingerprint") or None
    if gm_lora != arg_lora or abs(gm_sc - arg_sc) > 1e-6:
        sys.exit(f"[GPTQ-CACHE MISMATCH] cache lora={gm_lora!r} (scale={gm_sc}) != --lora={arg_lora!r} (scale={arg_sc})")
    if arg_lora is not None and gm_fp and arg_fp and gm_fp != arg_fp:
        sys.exit(f"[GPTQ-CACHE MISMATCH] cache lora_fingerprint={gm_fp[:12]} != current adapter {arg_fp[:12]}; regenerate GPTQ cache.")
    print(f"[GPTQ-CACHE] Verified meta.json parity (lora={gm_lora!r}, scale={gm_sc}, fp={(gm_fp or 'none')[:12]})")

def _write_amaple(out_ple: Path, ple_layer_idx: int, ple_keys: list[str], nsf: dict[str, tuple[Path, str]], lt, cfg: dict, ple_dtype: str, dev: str):
    import torch
    from safetensors import safe_open
    def shard_idx(k: str) -> int:
        m = re.search(r"shard_(\d+)\.weight$", k)
        return int(m.group(1)) if m else 0
    ple_keys = sorted(ple_keys, key=shard_idx)
    total_rows, hd = 0, 0
    for k in ple_keys:
        sf, ok = nsf[k]
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            sh = f.get_slice(ok).get_shape()
            total_rows += int(sh[0])
            hd = int(sh[1])
    ngram_size = int(cfg.get("ngram_size", 3))
    hpn = int(cfg.get("heads_per_ngram", 8))
    ngram_heads = (ngram_size - 1) * hpn
    if ple_dtype == "fp16": dt_code, data_bytes, scale_bytes = 0, total_rows * hd * 2, 0
    elif ple_dtype == "bf16": dt_code, data_bytes, scale_bytes = 2, total_rows * hd * 2, 0
    elif ple_dtype == "fp8": dt_code, data_bytes, scale_bytes = 1, total_rows * hd, total_rows * 2
    else: raise ValueError(f"Unsupported ple_dtype={ple_dtype}")
    hfmt = "<8s6I5Q"
    data_off = align_up(struct.calcsize(hfmt), 4096)
    scale_off = align_up(data_off + data_bytes, 128) if scale_bytes else 0
    s_parts = []
    with open(out_ple, "wb") as f:
        f.seek(data_off)
        for idx_k, k in enumerate(ple_keys):
            shard = lt(k)
            if ple_dtype == "fp16": f.write(shard.to(torch.float16).contiguous().cpu().numpy().tobytes())
            elif ple_dtype == "bf16":
                f.write(shard.to(torch.bfloat16).view(torch.uint16).contiguous().cpu().numpy().tobytes())
            else:
                nr = int(shard.shape[0])
                for r0 in range(0, nr, 262144):
                    db_c, sb_c = _fp8_quant(shard[r0 : r0 + 262144].to(dev))
                    f.write(db_c)
                    s_parts.append(sb_c)
            del shard
            if len(ple_keys) > 4 and ((idx_k + 1) % 32 == 0 or idx_k + 1 == len(ple_keys)):
                print(f"  [QWEN4 PLE] Streamed shard {idx_k + 1}/{len(ple_keys)}...")
        if scale_bytes:
            f.seek(scale_off)
            for sb_c in s_parts: f.write(sb_c)
        f.seek(0)
        f.write(
            struct.pack(
                hfmt,
                b"AMAPLE1\x00",
                1,
                int(ple_layer_idx),
                dt_code,
                hd,
                ngram_heads,
                ngram_size,
                total_rows,
                data_off,
                data_bytes,
                scale_off,
                scale_bytes,
            )
        )
    print(
        f"[QWEN4 PLE] Saved {out_ple} (rows={total_rows} hd={hd} heads={ngram_heads} dt={ple_dtype} size={(data_off + data_bytes + scale_bytes)/(1024**2):.1f} MB)"
    )

def cmd_convert(args):
    import torch
    from safetensors import safe_open
    for d in (WORKSPACE_DIR, MODELS_DIR, HF_CACHE_DIR): d.mkdir(parents=True, exist_ok=True)
    if args.model_dir: md = Path(args.model_dir)
    else:
        from huggingface_hub import snapshot_download
        md = Path(snapshot_download(repo_id=args.repo, cache_dir=str(HF_CACHE_DIR / "hub")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nsf: dict[str, tuple[Path, str]] = {}
    for sf in sorted(md.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if any(s in k for s in ("visual.", "vision_tower", "mtp.")): continue
                nsf[_norm_key(k)] = (sf, k)
    def lt(nk: str):
        sf, ok = nsf[nk]
        with safe_open(str(sf), framework="pt", device=dev) as f:
            return f.get_tensor(ok)
    lt, lora_info = _attach_lora_merger(lt, getattr(args, "lora", None), float(getattr(args, "lora_scale", 1.0)), dev)
    rcfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    cfg = {**rcfg, **rcfg.get("text_config", {})}
    vs = int(cfg.get("vocab_size", 248320))
    eos = cfg.get("eos_token_id", 248044)
    eos = int(eos[0] if isinstance(eos, list) else eos)
    id_to_b = [b""] * vs
    tok_json = md / "tokenizer-compat" / "tokenizer.json"
    if not tok_json.exists(): tok_json = md / "tokenizer.json"
    if tok_json.exists():
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        bd = _bpe_bd()
        for ks, tid in tj.get("model", {}).get("vocab", {}).items():
            if 0 <= tid < vs: id_to_b[tid] = bytes([bd[c] for c in ks]) if all(c in bd for c in ks) else ks.encode("utf-8")
        for ad in tj.get("added_tokens", []):
            tid = ad.get("id", -1)
            if 0 <= tid < vs: id_to_b[tid] = ad.get("content", "").encode("utf-8")
    vblob = b"".join(struct.pack("<H", len(b)) + b for b in id_to_b)
    nl = int(cfg.get("num_hidden_layers", 40))
    lora_suf = "-lora" if lora_info is not None else ""
    out_ama = Path(args.out) if args.out else (MODELS_DIR / f"{args.repo.split('/')[-1].lower()}-{args.profile}{lora_suf}.ama")
    out_ple = out_ama.with_suffix(".amaple")
    ple_shard_pat = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding(?:\.shard_\d+)?\.weight$")
    ple_groups: dict[int, list[str]] = {}
    for nk in nsf:
        m = ple_shard_pat.match(nk)
        if m: ple_groups.setdefault(int(m.group(1)), []).append(nk)
    if not getattr(args, "skip_ple", False):
        for pli, pkeys in sorted(ple_groups.items()): _write_amaple(out_ple, pli, pkeys, nsf, lt, cfg, args.ple_dtype, dev)
    jobs = []
    cons = set()
    for pkeys in ple_groups.values(): cons.update(pkeys)
    for l in range(nl):
        p = f"model.layers.{l}"
        for k3, tg in (
            ((f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight"), f"{p}.self_attn.qkv_proj.weight"),
            ((f"{p}.linear_attn.in_proj_qkv.weight", f"{p}.linear_attn.in_proj_z.weight"), f"{p}.linear_attn.in_proj_qkvz.weight"),
            ((f"{p}.linear_attn.in_proj_a.weight", f"{p}.linear_attn.in_proj_b.weight"), f"{p}.linear_attn.in_proj_ab.weight"),
        ):
            if all(k in nsf for k in k3):
                cons.update(k3)
                jobs.append((tg, "concat", k3))
    for nk in sorted(nsf):
        if nk not in cons: jobs.append((nk, "single", (nk,)))
    hfmt = "<8s10I5Q5I2f18IQ"
    v_off = align_up(struct.calcsize(hfmt) + len(jobs) * 184, 4096)
    p_off = align_up(v_off + len(vblob), 4096)
    H512 = make_rht_matrix(512, dev) if args.profile == "int4-safe" else None
    H1024 = make_rht_matrix(1024, dev) if args.profile == "int4-safe" else None
    fp8_layers = set(int(x) for x in str(getattr(args, "fp8_layers", "") or "").split(",") if x.strip())
    fp16_layers = set(int(x) for x in str(getattr(args, "fp16_layers", "") or "").split(",") if x.strip())
    nonmoe_int4 = str(getattr(args, "nonmoe_int4", "none") or "none")
    gptq_dir = Path(args.gptq_dir) if getattr(args, "gptq_dir", None) else None
    if gptq_dir is not None: _verify_gptq_meta(gptq_dir, lora_info, nonmoe_int4=nonmoe_int4.lower())
    gptq_cache: dict[int, dict] = {}
    nm_cache: dict[int, dict] = {}
    gr_cache: dict[int, dict] = {}
    nm_lm = None
    gr_mix = None
    if gptq_dir and nonmoe_int4 in ("gdn_lm", "gdn_qsa_lm", "gdn_sh_lm", "all", "all_gr"):
        lmp = gptq_dir / "nonmoe_lm_head.pt"
        if lmp.exists(): nm_lm = torch.load(lmp, map_location="cpu", weights_only=False)
    if gptq_dir and nonmoe_int4 == "all_gr":
        gmp = gptq_dir / "gr_mixer.pt"
        if gmp.exists(): gr_mix = torch.load(gmp, map_location="cpu", weights_only=False)
    print(f"[QWEN4 CONVERT] profile={args.profile} nonmoe={nonmoe_int4} gptq={gptq_dir} fp8_layers={sorted(fp8_layers)} fp16_layers={sorted(fp16_layers)} | jobs={len(jobs)} -> {out_ama}")
    with open(out_ama, "wb") as out_f:
        out_f.seek(v_off)
        out_f.write(vblob)
        out_f.seek(p_off)
        wa, cur = _make_wa(out_f, p_off)
        recs = []
        with torch.no_grad():
            for i, (nm, kd, keys) in enumerate(jobs, 1):
                used_gptq = False
                if gptq_dir and args.profile == "int4-safe" and "mlp.experts." in nm:
                    ml = re.search(r"model\.layers\.(\d+)\.", nm)
                    if ml and int(ml.group(1)) not in fp8_layers and int(ml.group(1)) not in fp16_layers:
                        li = int(ml.group(1))
                        if li not in gptq_cache:
                            lp = gptq_dir / f"layer_{li:02d}.pt"
                            if lp.exists():
                                gptq_cache.clear()
                                gptq_cache[li] = torch.load(lp, map_location="cpu", weights_only=False)
                        if li in gptq_cache and nm in gptq_cache[li]:
                            dt, sh, db, sb = gptq_cache[li][nm]
                            used_gptq = True
                if (not used_gptq) and gptq_dir and args.profile == "int4-safe" and _nonmoe_match(nm.lower(), nonmoe_int4):
                    if nm == "lm_head.weight" and nm_lm and nm in nm_lm:
                        dt, sh, db, sb = nm_lm[nm]
                        used_gptq = True
                    elif nm.startswith("model.hyper_connection_mixer.") and gr_mix and nm in gr_mix:
                        dt, sh, db, sb = gr_mix[nm]
                        used_gptq = True
                    else:
                        ml = re.search(r"model\.layers\.(\d+)\.", nm)
                        if ml:
                            li = int(ml.group(1))
                            if li not in nm_cache:
                                nmp = gptq_dir / f"nonmoe_l{li:02d}.pt"
                                if nmp.exists():
                                    nm_cache.clear()
                                    nm_cache[li] = torch.load(nmp, map_location="cpu", weights_only=False)
                            if li in nm_cache and nm in nm_cache[li]:
                                dt, sh, db, sb = nm_cache[li][nm]
                                used_gptq = True
                            elif nonmoe_int4 == "all_gr":
                                if li not in gr_cache:
                                    grp = gptq_dir / f"gr_l{li:02d}.pt"
                                    if grp.exists():
                                        gr_cache.clear()
                                        gr_cache[li] = torch.load(grp, map_location="cpu", weights_only=False)
                                if li in gr_cache and nm in gr_cache[li]:
                                    dt, sh, db, sb = gr_cache[li][nm]
                                    used_gptq = True
                if not used_gptq:
                    if kd == "concat":
                        t = torch.cat([lt(k) for k in keys], dim=0)
                        if lora_info is not None: t = lora_info["merge_tensor"](nm, t)
                    else: t = lt(keys[0])
                    dt, sh, db, sb = quant_qwen4_tensor(t, nm, args.profile, H512, H1024, dev, fp8_layers=fp8_layers, fp16_layers=fp16_layers, tier0_fp16=bool(getattr(args, "tier0_fp16", False)), lmhead_fp16=bool(getattr(args, "lmhead_fp16", False)), nonmoe_int4=nonmoe_int4, router_fp8=bool(getattr(args, "router_fp8", False)))
                    del t
                do, dl = wa(db)
                so, sl = wa(sb)
                recs.append((nm.encode("utf-8")[:95], dt, len(sh), (sh + [1, 1, 1, 1])[:4], do, dl, so, sl, 0, 0))
                if i % 50 == 0 or i == len(jobs): print(f"  [{i}/{len(jobs)}] {nm} -> {cur[0]/(1024**3):.2f} GB")
        tp = cur[0] - p_off
        am = 0
        ltp = cfg.get("layer_types", [])
        fi = int(cfg.get("full_attention_interval", 4))
        for li in range(min(64, nl)):
            if (ltp[li] == "full_attention") if li < len(ltp) else ((li + 1) % fi == 0): am |= 1 << li
        ple_mask = 0
        for pid in cfg.get("ple_layer_ids") or []:
            z_idx = int(pid) - 1
            if 0 <= z_idx < nl: ple_mask |= 1 << z_idx
        hd = int(cfg.get("head_dim", 256))
        rp = cfg.get("rope_parameters", {}) or {}
        rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))))
        rtheta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        gdn_sig = 1 if (cfg.get("output_gate_type") or cfg.get("hidden_act", "silu")) == "sigmoid" else 0
        ple_ed = int(cfg.get("ple_embed_dim") or cfg.get("hidden_size", 2048))
        out_f.seek(0)
        out_f.write(
            struct.pack(
                hfmt,
                b"AMA4090\x00",
                6,
                int(cfg.get("hidden_size", 2048)),
                int(cfg.get("moe_intermediate_size", 512)),
                nl,
                int(cfg.get("num_attention_heads", 16)),
                int(cfg.get("num_key_value_heads", 2)),
                hd,
                vs,
                eos,
                len(recs),
                am,
                v_off,
                len(vblob),
                p_off,
                tp,
                int(cfg.get("linear_num_key_heads", 16)),
                int(cfg.get("linear_num_value_heads", 32)),
                int(cfg.get("linear_key_head_dim", 128)),
                int(cfg.get("linear_value_head_dim", 128)),
                rot_dim,
                rtheta,
                eps,
                4,
                int(cfg.get("hc_count", 4)),
                int(cfg.get("hc_lowrank", 256)),
                int(cfg.get("num_experts", 256)),
                int(cfg.get("num_experts_per_tok", 8)),
                int(cfg.get("moe_intermediate_size", 512)),
                int(cfg.get("shared_expert_intermediate_size", 512)),
                1 if cfg.get("norm_topk_prob", True) else 0,
                int(cfg.get("indexer_n_heads", 4)),
                int(cfg.get("indexer_kv_heads", 1)),
                int(cfg.get("indexer_head_dim", 128)),
                int(cfg.get("indexer_budget", 2048)),
                int(cfg.get("indexer_compress_ratio", 4)),
                gdn_sig,
                int(cfg.get("ngram_size", 3)),
                int(cfg.get("heads_per_ngram", 8)),
                ple_ed,
                int(cfg.get("ple_conv_kernel_size", 4)),
                ple_mask,
            )
        )
        for r in recs: out_f.write(struct.pack("<96sII4Q6Q", r[0].ljust(96, b"\x00"), r[1], r[2], *r[3], *r[4:]))
    if lora_info is not None:
        n_used = len(lora_info["used_targets"])
        n_tot = len(lora_info["all_targets"])
        unused = sorted(k for k in (lora_info["all_targets"] - lora_info["used_targets"]) if not k.startswith("mtp."))
        if unused and gptq_dir is None:
            print(f"[LoRA WARN] Merged {n_used}/{n_tot} targets; {len(unused)} unused non-MTP targets (e.g. {unused[:3]})")
        elif gptq_dir is not None:
            print(f"[LoRA] Merged {n_used}/{n_tot} direct targets (remaining covered by verified GPTQ cache)")
        else: print(f"[LoRA] Merged {n_used}/{n_tot} adapter targets losslessly in FP32")
    print(f"[QWEN4 CONVERT] Done -> {out_ama} ({tp/(1024**3):.2f} GB)")

def cmd_convert_mtp(args):
    import torch
    from safetensors import safe_open
    for d in (WORKSPACE_DIR, MODELS_DIR, HF_CACHE_DIR): d.mkdir(parents=True, exist_ok=True)
    if args.model_dir: md = Path(args.model_dir)
    else:
        from huggingface_hub import snapshot_download
        md = Path(snapshot_download(repo_id=args.repo, cache_dir=str(HF_CACHE_DIR / "hub")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nsf: dict[str, tuple[Path, str]] = {}
    for sf in sorted(md.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                nk = _norm_key(k)
                if nk.startswith("mtp."): nsf[nk] = (sf, k)
    if not nsf: sys.exit(f"No mtp.* tensors found in {md}")
    def lt(nk: str):
        sf, ok = nsf[nk]
        with safe_open(str(sf), framework="pt", device=dev) as f:
            return f.get_tensor(ok)
    lt, lora_info = _attach_lora_merger(lt, getattr(args, "lora", None), float(getattr(args, "lora_scale", 1.0)), dev)
    rcfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    cfg = {**rcfg, **rcfg.get("text_config", {})}
    mcfg = cfg.get("mtp") or {}
    lora_suf = "-lora" if lora_info is not None else ""
    out_mtp = Path(args.out) if args.out else (MODELS_DIR / f"{args.repo.split('/')[-1].lower()}{lora_suf}.amamtp")
    jobs = []
    cons = set()
    p = "mtp.layers.0"
    qkv_k = (f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight")
    if all(k in nsf for k in qkv_k):
        cons.update(qkv_k)
        jobs.append((f"{p}.self_attn.qkv_proj.weight", "concat", qkv_k))
    for nk in sorted(nsf):
        if nk not in cons: jobs.append((nk, "single", (nk,)))
    hfmt = "<8s10I5Q5I2f18IQ"
    v_off = align_up(struct.calcsize(hfmt) + len(jobs) * 184, 4096)
    p_off = align_up(v_off, 4096)
    H512 = make_rht_matrix(512, dev) if args.profile == "int4-safe" else None
    H1024 = make_rht_matrix(1024, dev) if args.profile == "int4-safe" else None
    nonmoe_int4 = str(getattr(args, "nonmoe_int4", "none") or "none")
    print(f"[QWEN4 CONVERT-MTP] profile={args.profile} nonmoe={nonmoe_int4} | jobs={len(jobs)} -> {out_mtp}")
    with open(out_mtp, "wb") as out_f:
        out_f.seek(p_off)
        wa, cur = _make_wa(out_f, p_off)
        recs = []
        with torch.no_grad():
            for i, (nm, kd, keys) in enumerate(jobs, 1):
                if kd == "concat":
                    t = torch.cat([lt(k) for k in keys], dim=0)
                    if lora_info is not None: t = lora_info["merge_tensor"](nm, t)
                else: t = lt(keys[0])
                dt, sh, db, sb = quant_qwen4_tensor(t, nm, args.profile, H512, H1024, dev, nonmoe_int4=nonmoe_int4, router_fp8=False)
                del t
                do, dl = wa(db)
                so, sl = wa(sb)
                recs.append((nm.encode("utf-8")[:95], dt, len(sh), (sh + [1, 1, 1, 1])[:4], do, dl, so, sl, 0, 0))
        tp = cur[0] - p_off
        hd = int(cfg.get("head_dim", 256))
        rp = cfg.get("rope_parameters", {}) or {}
        rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))))
        rtheta = float(mcfg.get("rope_theta", rp.get("rope_theta", cfg.get("rope_theta", 10000000.0))))
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        out_f.seek(0)
        out_f.write(
            struct.pack(
                hfmt,
                b"AMA4090\x00",
                6,
                int(cfg.get("hidden_size", 2048)),
                int(cfg.get("moe_intermediate_size", 512)),
                1,
                int(cfg.get("num_attention_heads", 16)),
                int(cfg.get("num_key_value_heads", 2)),
                hd,
                int(cfg.get("vocab_size", 248320)),
                int(cfg.get("eos_token_id", 248044) if not isinstance(cfg.get("eos_token_id"), list) else cfg["eos_token_id"][0]),
                len(recs),
                1,
                v_off,
                0,
                p_off,
                tp,
                int(cfg.get("linear_num_key_heads", 16)),
                int(cfg.get("linear_num_value_heads", 32)),
                int(cfg.get("linear_key_head_dim", 128)),
                int(cfg.get("linear_value_head_dim", 128)),
                rot_dim,
                rtheta,
                eps,
                4,
                int(cfg.get("hc_count", 4)),
                int(cfg.get("hc_lowrank", 256)),
                int(cfg.get("num_experts", 256)),
                int(cfg.get("num_experts_per_tok", 8)),
                int(cfg.get("moe_intermediate_size", 512)),
                int(cfg.get("shared_expert_intermediate_size", 512)),
                1 if cfg.get("norm_topk_prob", True) else 0,
                int(cfg.get("indexer_n_heads", 4)),
                int(cfg.get("indexer_kv_heads", 1)),
                int(cfg.get("indexer_head_dim", 128)),
                int(cfg.get("indexer_budget", 2048)),
                int(cfg.get("indexer_compress_ratio", 4)),
                1,
                int(cfg.get("ngram_size", 3)),
                int(cfg.get("heads_per_ngram", 8)),
                int(cfg.get("ple_embed_dim") or cfg.get("hidden_size", 2048)),
                int(cfg.get("ple_conv_kernel_size", 4)),
                0,
            )
        )
        for r in recs: out_f.write(struct.pack("<96sII4Q6Q", r[0].ljust(96, b"\x00"), r[1], r[2], *r[3], *r[4:]))
    print(f"[QWEN4 CONVERT-MTP] Done -> {out_mtp} ({tp/(1024**2):.1f} MB / {tp/(1024**3):.2f} GB)")

def cmd_convert_shortlist(args):
    import numpy as np
    import torch
    from safetensors import safe_open
    src_sl = Path(args.vocab_ids) if args.vocab_ids else (ROOT_DIR / "workspace" / "userdata" / "dfly_shortlist_mix_20k_i4.bin")
    raw = src_sl.read_bytes()
    if len(raw) >= 32 and raw[:8] == b"E4SLI400":
        vs = struct.unpack("<I", raw[8:12])[0]
        ids_np = np.frombuffer(raw, dtype=np.int32, count=vs, offset=32).copy()
    else: ids_np = np.frombuffer(raw, dtype=np.int32).copy()
    vs = int(ids_np.shape[0])
    assert vs >= 1024 and (vs % 64) == 0, f"Invalid shortlist V_s={vs}"
    if args.model_dir: md = Path(args.model_dir)
    else:
        from huggingface_hub import snapshot_download
        md = Path(snapshot_download(repo_id=args.repo, cache_dir=str(HF_CACHE_DIR / "hub")))
    lm_loc: tuple[Path, str] | None = None
    for sf in sorted(md.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if _norm_key(k) == "lm_head.weight":
                    lm_loc = (sf, k)
                    break
        if lm_loc is not None: break
    if lm_loc is None: sys.exit(f"lm_head.weight not found in {md}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    def lt_lm(nk: str):
        sf_p, ok_k = lm_loc
        with safe_open(str(sf_p), framework="pt", device=dev) as f:
            return f.get_tensor(ok_k)
    lt_lm, _ = _attach_lora_merger(lt_lm, getattr(args, "lora", None), float(getattr(args, "lora_scale", 1.0)), dev)
    lm_t = lt_lm("lm_head.weight").cpu()
    ids_t = torch.from_numpy(ids_np.astype(np.int64))
    w_sub = lm_t[ids_t].contiguous()
    del lm_t
    _, K = w_sub.shape
    H512 = make_rht_matrix(512, dev) if (K % 1024) != 0 else None
    H1024 = make_rht_matrix(1024, dev) if (K % 1024) == 0 else None
    _, _, db, sb = quant_rht_i4(w_sub, H512, H1024, dev)
    del w_sub
    out_p = Path(args.out) if args.out else (ROOT_DIR / "workspace" / "userdata" / "qwen4_shortlist_mix_20k_i4.bin")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<8sIIQQ", b"E4SLI400", vs, K, len(db), len(sb)))
        f.write(ids_np.astype("<i4").tobytes())
        f.write(db)
        f.write(sb)
    tot_mb = (32 + len(ids_np) * 4 + len(db) + len(sb)) / (1024.0 * 1024.0)
    print(f"[QWEN4 SHORTLIST] Done -> {out_p} (V_s={vs} K={K} | {tot_mb:.2f} MB RHT-INT4 L2-CA)")

def main():
    ap = argparse.ArgumentParser(description="AMATERASU Qwen4 Isolated Builder & Converter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_bd = sub.add_parser("build")
    p_bd.add_argument("--exe-only", action="store_true")
    p_bd.add_argument("--clean", action="store_true")
    p_cv = sub.add_parser("convert")
    p_cv.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p_cv.add_argument("--model-dir", default=None)
    p_cv.add_argument("--out", default=None)
    p_cv.add_argument("--profile", choices=("fp16", "fp8", "int4-safe"), default="int4-safe")
    p_cv.add_argument("--ple-dtype", choices=("fp16", "bf16", "fp8"), default="fp16")
    p_cv.add_argument("--gptq-dir", default=None)
    p_cv.add_argument("--fp8-layers", default="")
    p_cv.add_argument("--fp16-layers", default="")
    p_cv.add_argument("--tier0-fp16", action="store_true")
    p_cv.add_argument("--lmhead-fp16", action="store_true")
    p_cv.add_argument("--nonmoe-int4", choices=("none", "gdn_mid", "gdn_sh", "gdn_lm", "gdn_qsa_lm", "gdn_sh_lm", "all", "all_gr"), default="none")
    p_cv.add_argument("--router-fp8", action="store_true")
    p_cv.add_argument("--skip-ple", action="store_true")
    p_cv.add_argument("--lora", default=None)
    p_cv.add_argument("--lora-scale", type=float, default=1.0)
    p_cm = sub.add_parser("convert-mtp")
    p_cm.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p_cm.add_argument("--model-dir", default=None)
    p_cm.add_argument("--out", default=None)
    p_cm.add_argument("--profile", choices=("fp16", "fp8", "int4-safe"), default="int4-safe")
    p_cm.add_argument("--nonmoe-int4", choices=("none", "all"), default="none")
    p_cm.add_argument("--lora", default=None)
    p_cm.add_argument("--lora-scale", type=float, default=1.0)
    p_sl = sub.add_parser("convert-shortlist")
    p_sl.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p_sl.add_argument("--model-dir", default=None)
    p_sl.add_argument("--vocab-ids", default=None)
    p_sl.add_argument("--out", default=None)
    p_cp = sub.add_parser("compress-ple")
    p_cp.add_argument("in_ple")
    p_cp.add_argument("out_ple")
    def cmd_compress_ple(a):
        import subprocess
        exe = BIN_DIR / "amaterasu_qwen4.exe"
        if not exe.exists(): sys.exit(f"Missing {exe}; run `python -B qwen4/qwen4_portable.py build` first.")
        raise SystemExit(subprocess.call([str(exe), "--compress-ple", str(a.in_ple), str(a.out_ple)]))
    p_sl.add_argument("--lora", default=None)
    p_sl.add_argument("--lora-scale", type=float, default=1.0)
    p_doc = sub.add_parser("doctor")
    p_doc.add_argument("--ama", default=None)
    p_doc.add_argument("--json", action="store_true")
    def cmd_doctor(a):
        from hw_profile import detect_hardware, format_doctor_report, recommend_qwen4_profile
        hw = detect_hardware()
        rec = recommend_qwen4_profile(hw, model_path=a.ama)
        if a.json:
            print(json.dumps({"hardware": hw, "recommended": rec}, ensure_ascii=False, indent=2))
        else:
            print(format_doctor_report(hw, rec))
    p_sv = sub.add_parser("serve")
    p_sv.add_argument("ama")
    p_sv.add_argument("--ple", default="auto")
    p_sv.add_argument("--mtp", default="auto")
    p_sv.add_argument("--dflash2", "--dmtp", dest="dflash2", default=None)
    p_sv.add_argument("--shortlist", default="auto")
    p_sv.add_argument("--loop-adapter", default=None)
    p_sv.add_argument("--loops", type=int, default=0)
    p_sv.add_argument("--loop-omega", type=float, default=-1.0)
    p_sv.add_argument("--loop-ref", choices=("", "first", "prev"), default="")
    p_sv.add_argument("--loop-coda", choices=("universal", "compact"), default="universal")
    p_sv.add_argument("--no-loop-bypass", action="store_true")
    p_sv.add_argument("--draft-k", default="auto")
    p_sv.add_argument("--dyn-k", default="auto")
    p_sv.add_argument("--verify-eps", type=float, default=0.0)
    p_sv.add_argument("--model-dir", default=None)
    p_sv.add_argument("--model-name", default=None)
    p_sv.add_argument("--answer-room", default="auto")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8044)
    p_sv.add_argument("--kv-bits", default="auto")
    p_sv.add_argument("--max-ctx", type=int, default=0)
    p_sv.add_argument("--kv-resident", default="auto")
    p_sv.add_argument("--vram-reserve-mb", default="auto")
    p_sv.add_argument("--moe-vram-layers", default="auto")
    p_sv.add_argument("--no-ram-cache", action="store_true")
    p_sv.add_argument("--ja-guard", choices=["auto", "on", "off"], default="auto")
    p_sv.add_argument("--moe-topk", type=int, default=0, help="Active MoE experts (0=model default 8, 16=Watch Your Norms Eq.4 boost)")
    p_sv.add_argument("--luckyspec", action="store_true", help="Enable LuckySpec (CoPrune cap=20, kmin=4 + DriftGuard)")
    p_sv.add_argument("--coprune-cap", type=int, default=0, help="LuckySpec CoPrune max unique experts per verify window (0=OFF)")
    p_sv.add_argument("--coprune-kmin", type=int, default=4, help="LuckySpec CoPrune per-token core experts to retain")
    p_sv.add_argument("--drift-guard", type=int, choices=[0, 1], default=0, help="LuckySpec DriftGuard relaxed accept with protected vocab + leaky ledger")
    p_sv.add_argument("--dg-eps", type=float, default=0.35)
    p_sv.add_argument("--dg-decay", type=float, default=0.85)
    p_sv.add_argument("--dg-cap", type=float, default=1.0)
    p_sv.add_argument("--lm-c2f", type=int, choices=[0, 1], default=0)
    def cmd_serve(a):
        import subprocess
        from hw_profile import detect_hardware, recommend_qwen4_profile
        exe = BIN_DIR / "amaterasu_qwen4.exe"
        if not exe.exists(): sys.exit(f"Missing {exe}; run `python -B qwen4/qwen4_portable.py build` first.")
        ama_p = Path(a.ama)
        hw = detect_hardware()
        rec = recommend_qwen4_profile(hw, model_path=ama_p)
        for w in rec.get("warnings") or []:
            print(f"[HW-WARN] {w}")
        kv_bits = rec["kv_bits"] if str(a.kv_bits).lower() == "auto" else int(a.kv_bits)
        kv_res = rec["kv_resident"] if str(a.kv_resident).lower() == "auto" else int(a.kv_resident)
        vram_res = rec["vram_reserve_mb"] if str(a.vram_reserve_mb).lower() == "auto" else int(a.vram_reserve_mb)
        moe_vram = str(a.moe_vram_layers).strip().lower()
        ple_arg = str(a.ple or "").strip()
        if ple_arg.lower() == "none":
            use_ple_path = None
        elif ple_arg.lower() in ("", "auto"):
            cands_ple = [
                ama_p.with_suffix(".amaple"),
                ama_p.parent / "qwen4-35b-a3b-df11.amaple",
                ama_p.parent / "qwen4-35b-a3b-int4-gptq.amaple",
            ]
            cands_ple += sorted(ama_p.parent.glob("*df11*.amaple"))
            cands_ple += sorted(ama_p.parent.glob("*qwen4*.amaple"))
            use_ple_path = next((str(p) for p in cands_ple if p.exists()), None)
        else:
            use_ple_path = ple_arg
        mtp_arg = str(a.mtp or "").strip()
        if mtp_arg.lower() == "none":
            use_mtp_path = None
        elif mtp_arg.lower() in ("", "auto"):
            if rec["use_mtp"]:
                is_lora = "ja-lora" in ama_p.name.lower()
                cands_mtp = []
                if is_lora:
                    cands_mtp += sorted(ama_p.parent.glob("*ja-lora*1207*.amamtp"))
                    cands_mtp += sorted(ama_p.parent.glob("*ja-lora*.amamtp"))
                cands_mtp += [ama_p.with_suffix(".amamtp"), ama_p.parent / "qwen4-35b-a3b.amamtp"]
                cands_mtp += sorted(ama_p.parent.glob("*qwen4*.amamtp"))
                use_mtp_path = next((str(p) for p in cands_mtp if p.exists()), None)
            else:
                use_mtp_path = None
        else:
            use_mtp_path = mtp_arg
            if not rec["use_mtp"] and str(a.kv_bits).lower() == "auto":
                print("[HW-AUTO] 8GB VRAM tier detected: keeping --mtp as explicitly requested; pass --mtp none if VRAM is tight.")
        draft_k = (4 if use_mtp_path else 0) if str(a.draft_k).lower() == "auto" else int(a.draft_k)
        dyn_k = (0.35 if use_mtp_path else 0.0) if str(a.dyn_k).lower() == "auto" else float(a.dyn_k)
        sl_arg = str(a.shortlist or "").strip()
        if not use_mtp_path or sl_arg.lower() == "none":
            use_sl_path = None
        elif sl_arg.lower() in ("", "auto"):
            is_lora = "ja-lora" in ama_p.name.lower()
            ud = ROOT_DIR / "workspace" / "userdata"
            cands_sl = []
            if is_lora:
                cands_sl += [
                    ama_p.parent / "qwen4_shortlist_ja_lora_24k_i4.bin",
                    ama_p.parent / "qwen4_shortlist_ja_lora_20k_i4.bin",
                    ud / "qwen4_shortlist_ja_lora_24k_i4.bin",
                    ud / "qwen4_shortlist_ja_lora_20k_i4.bin",
                ]
            cands_sl += [
                ama_p.parent / "qwen4_shortlist_mix_24k_i4.bin",
                ama_p.parent / "qwen4_shortlist_mix_20k_i4.bin",
                ud / "qwen4_shortlist_mix_24k_i4.bin",
                ud / "qwen4_shortlist_mix_20k_i4.bin",
            ]
            use_sl_path = next((str(p) for p in cands_sl if p.exists()), None)
        else:
            use_sl_path = sl_arg
        print(
            f"[HW-AUTO] {hw['gpu_name']} ({hw['vram_free_gb']:.1f}/{hw['vram_total_gb']:.1f} GB VRAM, "
            f"{hw['ram_avail_gb']:.1f}/{hw['ram_total_gb']:.1f} GB RAM) -> tier={rec['tier']}, "
            f"kv={kv_bits}b, kv_res={kv_res}, res={vram_res}MB, moe_vram={moe_vram}, "
            f"ple={'ON' if use_ple_path else 'OFF'}, mtp={'ON' if use_mtp_path else 'OFF'}(k={draft_k},dk={dyn_k:.2f},sl={'ON' if use_sl_path else 'OFF'})"
        )
        cmd = [
            str(exe),
            str(a.ama),
            "--host",
            str(a.host),
            "--port",
            str(a.port),
            "--kv-bits",
            str(kv_bits),
            "--draft-k",
            str(draft_k),
            "--eps",
            str(a.verify_eps),
            "--answer-room",
            str(a.answer_room),
            "--moe-vram-layers",
            str(moe_vram),
        ]
        if a.no_ram_cache or rec["no_ram_cache"]:
            cmd += ["--no-ram-cache"]
        if use_ple_path: cmd += ["--ple", str(use_ple_path)]
        if use_mtp_path: cmd += ["--mtp", str(use_mtp_path)]
        if a.dflash2: cmd += ["--dflash2", str(a.dflash2)]
        if use_sl_path: cmd += ["--shortlist", str(use_sl_path)]
        elif use_mtp_path and sl_arg.lower() == "none": cmd += ["--shortlist", "none"]
        if a.loop_adapter:
            cmd += ["--loop-adapter", str(a.loop_adapter), "--loop-coda", str(a.loop_coda)]
            if a.loops >= 2: cmd += ["--loops", str(a.loops)]
            if a.loop_omega >= 0.0: cmd += ["--loop-omega", str(a.loop_omega)]
            if a.loop_ref: cmd += ["--loop-ref", str(a.loop_ref)]
            if a.no_loop_bypass: cmd += ["--no-loop-bypass"]
        if a.model_dir: cmd += ["--tokenizer", str(a.model_dir)]
        if a.model_name: cmd += ["--model-name", str(a.model_name)]
        if a.max_ctx: cmd += ["--max-ctx", str(a.max_ctx)]
        if kv_res > 0: cmd += ["--kv-resident", str(kv_res)]
        if vram_res != 384: cmd += ["--vram-reserve-mb", str(vram_res)]
        if a.ja_guard != "auto": cmd += ["--ja-guard", str(a.ja_guard)]
        if a.moe_topk > 0: cmd += ["--moe-topk", str(a.moe_topk)]
        if a.luckyspec: cmd += ["--luckyspec"]
        if a.coprune_cap > 0: cmd += ["--coprune-cap", str(a.coprune_cap)]
        if a.coprune_kmin != 4: cmd += ["--coprune-kmin", str(a.coprune_kmin)]
        if a.drift_guard: cmd += ["--drift-guard", "1"]
        if a.dg_eps != 0.35: cmd += ["--dg-eps", str(a.dg_eps)]
        if a.dg_decay != 0.85: cmd += ["--dg-decay", str(a.dg_decay)]
        if a.dg_cap != 1.0: cmd += ["--dg-cap", str(a.dg_cap)]
        if a.lm_c2f: cmd += ["--lm-c2f", str(a.lm_c2f)]
        if dyn_k > 0.0: cmd += ["--dyn-k", str(dyn_k)]
        raise SystemExit(subprocess.call(cmd))
    args = ap.parse_args()
    {"build": cmd_build, "convert": cmd_convert, "convert-mtp": cmd_convert_mtp, "convert-shortlist": cmd_convert_shortlist, "compress-ple": cmd_compress_ple, "doctor": cmd_doctor, "serve": cmd_serve}[args.cmd](args)
if __name__ == "__main__": main()
