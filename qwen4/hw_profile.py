"""Hardware detection and automatic Qwen4 profile recommendation for RTX 40-series (sm_89)."""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Any


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _query_system_ram_gb() -> tuple[float, float]:
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                gb = 1024.0 ** 3
                return round(st.ullTotalPhys / gb, 2), round(st.ullAvailPhys / gb, 2)
        except Exception:
            pass
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    info[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot = info.get("MemTotal", 0) / (1024.0 ** 2)
        avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024.0 ** 2)
        return round(tot, 2), round(avail, 2)
    except Exception:
        return 0.0, 0.0


def _query_nvidia_smi() -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if cp.returncode != 0 or not cp.stdout.strip():
            return {}
        line = cp.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return {}
        name = parts[0]
        cc = parts[1]
        tot_mb = float(parts[2])
        free_mb = float(parts[3])
        drv = parts[4] if len(parts) >= 5 else ""
        return {
            "gpu_name": name,
            "compute_cap": cc,
            "vram_total_gb": round(tot_mb / 1024.0, 2),
            "vram_free_gb": round(free_mb / 1024.0, 2),
            "driver_version": drv,
        }
    except Exception:
        return {}


def detect_hardware() -> dict[str, Any]:
    """Detect GPU (via nvidia-smi), system RAM, and CPU core count."""
    gpu = _query_nvidia_smi()
    ram_total, ram_avail = _query_system_ram_gb()
    cc = str(gpu.get("compute_cap") or "")
    is_sm89 = cc == "8.9"
    return {
        "gpu_detected": bool(gpu),
        "gpu_name": str(gpu.get("gpu_name") or "Unknown GPU"),
        "compute_cap": cc or "unknown",
        "sm_arch": f"sm_{cc.replace('.', '')}" if "." in cc else "unknown",
        "is_sm89": is_sm89,
        "driver_version": str(gpu.get("driver_version") or ""),
        "vram_total_gb": float(gpu.get("vram_total_gb") or 0.0),
        "vram_free_gb": float(gpu.get("vram_free_gb") or 0.0),
        "ram_total_gb": ram_total,
        "ram_avail_gb": ram_avail,
        "cpu_cores": int(os.cpu_count() or 4),
    }


def recommend_qwen4_profile(hw: dict[str, Any], model_path: str | Path | None = None) -> dict[str, Any]:
    """Compute recommended Qwen4-35B-A3B runtime settings for detected RTX 40-series hardware."""
    vram_tot = float(hw.get("vram_total_gb") or 0.0)
    vram_free = float(hw.get("vram_free_gb") or vram_tot)
    ram_tot = float(hw.get("ram_total_gb") or 0.0)
    ram_avail = float(hw.get("ram_avail_gb") or ram_tot)
    is_sm89 = bool(hw.get("is_sm89", False))

    model_gb = 18.75
    if model_path:
        try:
            p = Path(model_path)
            if p.exists():
                model_gb = p.stat().st_size / (1024.0 ** 3)
        except Exception:
            pass

    # Qwen4-35B-A3B INT4 footprint estimates:
    # Non-MoE (excl. host embed) ~1.9 GB, MoE 40 layers ~15.94 GB (~0.40 GB/layer)
    total_layers = 40
    non_moe_gb = 1.95
    work_and_kv_gb = 1.35 if vram_tot < 20.0 else 1.80
    moe_per_layer_gb = max(0.25, (max(0.0, model_gb - 2.85)) / total_layers)

    if vram_tot >= 22.0:
        tier = "24gb+"
        # Models >= 19.8 GB (e.g. hq-fast-v3.ama 20.85 GB) use native sm_89 FP8 KV (near-lossless, -50% KV VRAM)
        # so all 40/40 MoE layers fit comfortably in 24GB VRAM with 16K resident KV.
        kv_bits = 8 if model_gb >= 19.8 else 16
        kv_resident = 16384
        vram_reserve_mb = 512
        use_mtp = True
    elif vram_tot >= 15.0:
        tier = "16gb"
        kv_bits = 4
        kv_resident = 0
        vram_reserve_mb = 384
        use_mtp = True
    elif vram_tot >= 11.0:
        tier = "12gb"
        kv_bits = 4
        kv_resident = 0
        vram_reserve_mb = 384
        use_mtp = True
    elif vram_tot >= 7.0:
        tier = "8gb"
        kv_bits = 4
        kv_resident = 0
        vram_reserve_mb = 320
        use_mtp = False
    else:
        tier = "unsupported"
        kv_bits = 4
        kv_resident = 0
        vram_reserve_mb = 256
        use_mtp = False

    mtp_gb = 0.50 if use_mtp else 0.0
    fixed_gb = non_moe_gb + work_and_kv_gb + mtp_gb + (vram_reserve_mb / 1024.0)
    avail_for_moe = max(0.0, vram_free - fixed_gb)
    est_vram_layers = min(total_layers, int(avail_for_moe / moe_per_layer_gb))
    est_offload_layers = total_layers - est_vram_layers
    est_offload_ram_gb = round(est_offload_layers * moe_per_layer_gb + 0.95, 2)
    no_ram_cache = (est_offload_layers > 0) or (ram_tot > 0.0 and ram_tot < model_gb * 2.4)

    warnings: list[str] = []
    if not hw.get("gpu_detected"):
        warnings.append("NVIDIA GPU が検出されませんでした (nvidia-smi が利用不可)。")
    elif not is_sm89:
        warnings.append(
            f"検出 GPU ({hw.get('gpu_name')}, {hw.get('sm_arch')}) は RTX 4000 シリーズ (sm_89) ではありません。"
            " 現行バイナリは sm_89 専用ビルドです。"
        )
    if vram_tot > 0.0 and vram_tot < 7.0:
        warnings.append(f"VRAM が {vram_tot:.1f} GB と不足しています (推奨最低: RTX 4060 8GB VRAM)。")
    if est_offload_layers > 0 and ram_tot > 0.0:
        if ram_tot < est_offload_ram_gb + 4.0:
            warnings.append(
                f"システム RAM ({ram_tot:.1f} GB) がオフロード必要量 (約 {est_offload_ram_gb:.1f} GB + OS) に対して不足しています。"
                " INT4 モデルでは 32GB RAM 以上を推奨します (16GB RAM 向けは今後 3-bit MoE で対応予定)。"
            )
        elif ram_avail < est_offload_ram_gb + 1.0:
            warnings.append(
                f"現在の空き RAM ({ram_avail:.1f} GB) が不足気味です (必要目安: {est_offload_ram_gb:.1f} GB)。他のアプリを閉じると安定します。"
            )

    return {
        "tier": tier,
        "supported": bool(hw.get("gpu_detected") and is_sm89 and vram_tot >= 7.0),
        "kv_bits": kv_bits,
        "kv_resident": kv_resident,
        "vram_reserve_mb": vram_reserve_mb,
        "use_mtp": use_mtp,
        "moe_vram_layers": "auto",
        "est_moe_vram_layers": est_vram_layers,
        "est_moe_offload_layers": est_offload_layers,
        "est_offload_ram_gb": est_offload_ram_gb,
        "no_ram_cache": no_ram_cache,
        "model_gb": round(model_gb, 2),
        "warnings": warnings,
    }


def format_doctor_report(hw: dict[str, Any], rec: dict[str, Any]) -> str:
    lines = [
        "=== AMATERASU Qwen4 Hardware Doctor ===",
        f"  GPU         : {hw.get('gpu_name')} ({hw.get('sm_arch')}, driver {hw.get('driver_version') or 'n/a'})",
        f"  VRAM        : {hw.get('vram_free_gb', 0.0):.2f} GB free / {hw.get('vram_total_gb', 0.0):.2f} GB total",
        f"  System RAM  : {hw.get('ram_avail_gb', 0.0):.2f} GB avail / {hw.get('ram_total_gb', 0.0):.2f} GB total",
        f"  CPU Cores   : {hw.get('cpu_cores', 0)}",
        f"  RTX 40 Tier : {rec.get('tier')} ({'OK sm_89' if rec.get('supported') else 'CHECK WARNINGS'})",
        "--- Recommended Qwen4 Runtime Profile ---",
        f"  Model Est.  : {rec.get('model_gb', 18.75):.2f} GB (.ama)",
        f"  MoE Split   : {rec.get('est_moe_vram_layers')}/40 layers in VRAM, {rec.get('est_moe_offload_layers')}/40 layers in Host RAM (~{rec.get('est_offload_ram_gb'):.2f} GB RAM)",
        f"  KV Cache    : --kv-bits {rec.get('kv_bits')} --kv-resident {rec.get('kv_resident')} --vram-reserve-mb {rec.get('vram_reserve_mb')}",
        f"  MTP Draft   : {'enabled' if rec.get('use_mtp') else 'auto-disabled (save VRAM)'}",
        f"  RAM Cache   : {'direct streaming (--no-ram-cache)' if rec.get('no_ram_cache') else 'resident RAM cache'}",
    ]
    for w in rec.get("warnings") or []:
        lines.append(f"  [WARN] {w}")
    return "\n".join(lines)
