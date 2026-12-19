# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, math, struct, sys
from pathlib import Path
import numpy as np, torch
from safetensors import safe_open
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
for _p in (str(QWEN4_DIR), str(ROOT_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from qwen4_portable import _make_wa, make_rht_matrix, quant_rht_i4

def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)
DF2_MAGIC = b"AMADF2\x00\x00"
DF2_HDR_FMT = "<8s16I8i2f2I4Q"
DF2_DESC_FMT = "<96sII4Q6Q"
HOST_ZEROCOPY_TENSORS = {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"}

def dequant_rht_i4(
    packed_bytes: bytes,
    scale_bytes: bytes,
    shape: list[int],
    H512: torch.Tensor,
    H1024: torch.Tensor,
    device: str,
) -> torch.Tensor:
    t_shape = list(shape)
    N = math.prod(t_shape[:-1])
    K = t_shape[-1]
    if K % 1024 == 0: B, Hm = 1024, H1024
    elif K % 512 == 0: B, Hm = 512, H512
    else: raise ValueError(f"K={K} must be divisible by 512 or 1024 for RHT-INT4")
    pu32 = torch.from_numpy(np.frombuffer(packed_bytes, dtype=np.uint32).copy().reshape(N, K // 8)).to(device=device, dtype=torch.int64)
    sc = torch.from_numpy(np.frombuffer(scale_bytes, dtype=np.float16).copy().reshape(N, K // 64, 1)).to(device=device, dtype=torch.float32)
    shf = torch.tensor([0, 8, 16, 24], device=device, dtype=torch.int64)
    q_even = (pu32.unsqueeze(-1) >> shf) & 0xF
    q_odd = (pu32.unsqueeze(-1) >> (shf + 4)) & 0xF
    q = torch.stack([q_even, q_odd], dim=-1).reshape(N, K // 8, 8) - 8
    wg_hat = q.to(torch.float32).reshape(N, K // 64, 64) * sc
    ks = torch.arange(K, device=device, dtype=torch.int64)
    h = (ks * 0x9E3779B1) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    signs = torch.where((h & 1) == 1, -1.0, 1.0).to(torch.float32).unsqueeze(0)
    w_hat = (wg_hat.reshape(N, K // B, B) @ Hm).reshape(N, K) * signs
    return w_hat.reshape(t_shape)

def _unpack_descs(raw: bytes, count: int, desc_size: int) -> list[dict]:
    items = []
    for i in range(count):
        d = struct.unpack(DF2_DESC_FMT, raw[i * desc_size : (i + 1) * desc_size])
        name = d[0].split(b"\x00", 1)[0].decode("utf-8")
        dtype = int(d[1])
        ndim = int(d[2])
        shape = [int(x) for x in d[3 : 3 + ndim]]
        items.append({
            "name": name,
            "dtype": dtype,
            "ndim": ndim,
            "shape": shape,
            "data_off": int(d[7]),
            "data_len": int(d[8]),
            "scale_off": int(d[9]),
            "scale_len": int(d[10]),
            "outlier_off": int(d[11]),
            "outlier_len": int(d[12]),
        })
    return items

def load_amadf2(path: str | Path, device: str = "cpu", dequant_dtype: str = "float32") -> tuple[dict, dict[str, torch.Tensor], dict]:
    path = Path(path)
    hdr_size = struct.calcsize(DF2_HDR_FMT)
    desc_size = struct.calcsize(DF2_DESC_FMT)
    with open(path, "rb") as f:
        hdr_bytes = f.read(hdr_size)
        if len(hdr_bytes) != hdr_size: raise ValueError(f"Truncated header in {path}")
        header = struct.unpack(DF2_HDR_FMT, hdr_bytes)
        magic = header[0]
        if magic != DF2_MAGIC: raise ValueError(f"Bad magic: {magic!r}")
        (
            version,
            hidden_size,
            intermediate_size,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            vocab_size,
            block_size,
            sliding_window,
            mask_token_id,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            num_aux_layers,
        ) = header[1:17]
        aux_layers = list(header[17:25])
        if version not in (1, 2): raise ValueError(f"Unsupported DF2 version: {version}")
        rope_theta, rms_norm_eps = header[25], header[26]
        num_gpu_tensors, num_host_tensors = header[27], header[28]
        gpu_payload_offset, gpu_payload_bytes = header[29], header[30]
        host_payload_offset, host_payload_bytes = header[31], header[32]
        header_dict = {
            "version": version,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_layers": num_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "block_size": block_size,
            "sliding_window": sliding_window,
            "mask_token_id": mask_token_id,
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
            "num_aux_layers": num_aux_layers,
            "aux_layers": aux_layers,
            "rope_theta": rope_theta,
            "rms_norm_eps": rms_norm_eps,
            "num_gpu_tensors": num_gpu_tensors,
            "num_host_tensors": num_host_tensors,
            "gpu_payload_offset": gpu_payload_offset,
            "gpu_payload_bytes": gpu_payload_bytes,
            "host_payload_offset": host_payload_offset,
            "host_payload_bytes": host_payload_bytes,
        }
        gpu_desc_raw = f.read(num_gpu_tensors * desc_size)
        host_desc_raw = f.read(num_host_tensors * desc_size)
        gpu_descs = _unpack_descs(gpu_desc_raw, num_gpu_tensors, desc_size)
        host_descs = _unpack_descs(host_desc_raw, num_host_tensors, desc_size)
        H512 = None
        H1024 = None
        tensors: dict[str, torch.Tensor] = {}
        meta = {"gpu_count": num_gpu_tensors, "host_count": num_host_tensors, "dtypes": {}, "gpu_descs": gpu_descs, "host_descs": host_descs}
        for d in gpu_descs:
            f.seek(gpu_payload_offset + d["data_off"])
            raw = f.read(d["data_len"])
            if d["dtype"] == 0:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(d["shape"])).to(device)
                if dequant_dtype == "float32": t = t.to(torch.float32)
            elif d["dtype"] == 4:
                f.seek(gpu_payload_offset + d["scale_off"])
                sc_raw = f.read(d["scale_len"])
                if H512 is None:
                    H512 = make_rht_matrix(512, device)
                    H1024 = make_rht_matrix(1024, device)
                t = dequant_rht_i4(raw, sc_raw, d["shape"], H512, H1024, device)
                if dequant_dtype == "float16": t = t.to(torch.float16)
            else: raise ValueError(f"Unknown dtype {d['dtype']} for GPU tensor {d['name']}")
            tensors[d["name"]] = t
            meta["dtypes"][d["name"]] = d["dtype"]
        for d in host_descs:
            f.seek(host_payload_offset + d["data_off"])
            raw = f.read(d["data_len"])
            if d["dtype"] == 0:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(d["shape"])).to(device)
                if dequant_dtype == "float32": t = t.to(torch.float32)
            else: raise ValueError(f"Unknown dtype {d['dtype']} for Host tensor {d['name']}")
            tensors[d["name"]] = t
            meta["dtypes"][d["name"]] = d["dtype"]
    return header_dict, tensors, meta

def convert(weights_path: str | Path, config_path: str | Path, out_path: str | Path, quant_conv_proj: bool = False, device: str = "cpu") -> None:
    weights_path = Path(weights_path)
    config_path = Path(config_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dflash_cfg = cfg.get("dflash_config", {})
    H512 = make_rht_matrix(512, device)
    H1024 = make_rht_matrix(1024, device)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if not torch.isfinite(t.float()).all(): raise ValueError(f"Non-finite values in input tensor {k}")
            tensors[k] = t.to(device)
    host_keys = sorted(k for k in tensors if k in HOST_ZEROCOPY_TENSORS)
    gpu_keys = sorted(k for k in tensors if k not in HOST_ZEROCOPY_TENSORS)
    is_dmtp = bool(dflash_cfg.get("mtp")) or bool(dflash_cfg.get("mtp_prefix"))
    rht_i4_names: set[str] = set()
    for k in gpu_keys:
        if k == "fc.weight": rht_i4_names.add(k)
        elif "self_attn." in k and k.endswith("_proj.weight"): rht_i4_names.add(k)
        elif "mlp." in k and k.endswith("_proj.weight"): rht_i4_names.add(k)
    if is_dmtp and "mtp_prefix_conditioner.down_proj.weight" in gpu_keys:
        rht_i4_names.add("mtp_prefix_conditioner.down_proj.weight")
    if quant_conv_proj:
        for k in gpu_keys:
            if (
                k.endswith("attention_conv.kernel_projection.weight")
                or k.endswith("mlp_conv.kernel_projection.weight")
                or k == "candidate_selector.hidden_projection.weight"
            ):
                rht_i4_names.add(k)
    gpu_descs = []
    host_descs = []
    gpu_payload_parts = []
    host_payload_parts = []
    gpu_rht4_cnt = 0
    gpu_fp16_cnt = 0
    with torch.no_grad():
        for k in gpu_keys:
            t = tensors[k]
            if k in rht_i4_names:
                dtype, shape, packed_bytes, scale_bytes = quant_rht_i4(t, H512, H1024, device)
                gpu_rht4_cnt += 1
            else:
                amax = float(t.float().abs().max().item())
                if not math.isfinite(amax) or amax >= 65000.0:
                    raise ValueError(f"FP16 overflow/non-finite in {k}: abs_max={amax}")
                t16 = t.to(torch.float16).contiguous()
                dtype = 0
                shape = list(t.shape)
                packed_bytes = t16.cpu().numpy().tobytes()
                scale_bytes = b""
                gpu_fp16_cnt += 1
            name_bytes = k.encode("utf-8")[:95].ljust(96, b"\x00")
            ndim = len(shape)
            shape_padded = (shape + [0, 0, 0, 0])[:4]
            gpu_descs.append((name_bytes, dtype, ndim, shape_padded, len(packed_bytes), len(scale_bytes)))
            gpu_payload_parts.append((packed_bytes, scale_bytes))
        for k in host_keys:
            t = tensors[k]
            amax = float(t.float().abs().max().item())
            if not math.isfinite(amax) or amax >= 65000.0:
                raise ValueError(f"FP16 overflow/non-finite in host tensor {k}: abs_max={amax}")
            t16 = t.to(torch.float16).contiguous()
            dtype = 0
            shape = list(t.shape)
            packed_bytes = t16.cpu().numpy().tobytes()
            name_bytes = k.encode("utf-8")[:95].ljust(96, b"\x00")
            ndim = len(shape)
            shape_padded = (shape + [0, 0, 0, 0])[:4]
            host_descs.append((name_bytes, dtype, ndim, shape_padded, len(packed_bytes), 0))
            host_payload_parts.append((packed_bytes, b""))
    num_gpu = len(gpu_descs)
    num_host = len(host_descs)
    hdr_size = struct.calcsize(DF2_HDR_FMT)
    desc_size = struct.calcsize(DF2_DESC_FMT)
    assert hdr_size == 152, f"Unexpected header size {hdr_size}"
    assert desc_size == 184, f"Unexpected desc size {desc_size}"
    gpu_payload_offset = align_up(hdr_size + (num_gpu + num_host) * desc_size, 4096)
    with open(out_path, "wb") as out_f:
        out_f.write(b"\x00" * gpu_payload_offset)
        out_f.seek(gpu_payload_offset)
        wa_g, cur_g = _make_wa(out_f, gpu_payload_offset)
        gpu_offsets = []
        for packed_bytes, scale_bytes in gpu_payload_parts:
            off_p, len_p = wa_g(packed_bytes)
            off_s, len_s = wa_g(scale_bytes) if scale_bytes else (0, 0)
            gpu_offsets.append((off_p, len_p, off_s, len_s))
        gpu_payload_bytes = cur_g[0] - gpu_payload_offset
        host_payload_offset = align_up(gpu_payload_offset + gpu_payload_bytes, 4096)
        pad_h = host_payload_offset - (gpu_payload_offset + gpu_payload_bytes)
        if pad_h > 0: out_f.write(b"\x00" * pad_h)
        out_f.seek(host_payload_offset)
        wa_h, cur_h = _make_wa(out_f, host_payload_offset)
        host_offsets = []
        for packed_bytes, _ in host_payload_parts:
            off_p, len_p = wa_h(packed_bytes)
            host_offsets.append((off_p, len_p))
        host_payload_bytes = cur_h[0] - host_payload_offset
        target_layer_ids = [int(x) for x in dflash_cfg.get("target_layer_ids", [])]
        if len(target_layer_ids) > 8: raise ValueError(f"Too many target_layer_ids: {len(target_layer_ids)}")
        is_dmtp = bool(dflash_cfg.get("mtp")) or bool(dflash_cfg.get("mtp_prefix"))
        version = 2 if is_dmtp else 1
        aux_ids_out = [1000 + x if (is_dmtp and x < 1000) else x for x in target_layer_ids]
        aux_layers_padded = aux_ids_out + [-1] * (8 - len(aux_ids_out))
        swa_out = int(dflash_cfg.get("swa_window_size", cfg.get("sliding_window", 2048))) if is_dmtp else int(cfg["sliding_window"])
        hdr = struct.pack(
            DF2_HDR_FMT,
            DF2_MAGIC,
            version,
            int(cfg["hidden_size"]),
            int(cfg["intermediate_size"]),
            int(cfg["num_hidden_layers"]),
            int(cfg["num_attention_heads"]),
            int(cfg["num_key_value_heads"]),
            int(cfg["head_dim"]),
            int(cfg["vocab_size"]),
            int(cfg["block_size"]),
            swa_out,
            int(dflash_cfg["mask_token_id"]),
            int(dflash_cfg["conv_kernel_size"]),
            int(dflash_cfg["conv_group_size"]),
            int(dflash_cfg["selector_rank"]),
            int(dflash_cfg["selector_top_k"]),
            len(aux_ids_out),
            *aux_layers_padded,
            float(cfg["rope_theta"]),
            float(cfg["rms_norm_eps"]),
            num_gpu,
            num_host,
            gpu_payload_offset,
            gpu_payload_bytes,
            host_payload_offset,
            host_payload_bytes,
        )
        out_f.seek(0)
        out_f.write(hdr)
        for (name_bytes, dtype, ndim, shape_padded, _, _), (off_p, len_p, off_s, len_s) in zip(gpu_descs, gpu_offsets):
            out_f.write(struct.pack(DF2_DESC_FMT, name_bytes, dtype, ndim, *shape_padded, off_p, len_p, off_s, len_s, 0, 0))
        for (name_bytes, dtype, ndim, shape_padded, _, _), (off_p, len_p) in zip(host_descs, host_offsets):
            out_f.write(struct.pack(DF2_DESC_FMT, name_bytes, dtype, ndim, *shape_padded, off_p, len_p, 0, 0, 0, 0))
    file_bytes = out_path.stat().st_size
    gpu_mb = gpu_payload_bytes / (1024 * 1024)
    host_mb = host_payload_bytes / (1024 * 1024)
    total_mb = file_bytes / (1024 * 1024)
    print(
        f"[CONVERT AMADF2] out={out_path} | gpu_rht4={gpu_rht4_cnt} gpu_fp16={gpu_fp16_cnt} "
        f"host_fp16={num_host} | gpu_payload={gpu_mb:.2f} MB | host_payload={host_mb:.2f} MB | "
        f"total={total_mb:.2f} MB | 0 NaN/Inf",
        flush=True,
    )

def main() -> None:
    ap = argparse.ArgumentParser(description="Convert DFlash2 warm-start safetensors to .amadf2")
    ap.add_argument("--weights", default=str(ROOT_DIR / "workspace" / "userdata" / "dflash2_ja_warmstart.safetensors"))
    ap.add_argument("--config", default=str(ROOT_DIR / "workspace" / "models" / "qwen4-35b-a3b-dflash2" / "config.json"))
    ap.add_argument("--out", default=str(ROOT_DIR / "workspace" / "models" / "qwen4-35b-a3b-ja-dflash2.amadf2"))
    ap.add_argument("--quant-conv-proj", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()
    convert(args.weights, args.config, args.out, quant_conv_proj=args.quant_conv_proj, device=args.device)
if __name__ == "__main__": main()
