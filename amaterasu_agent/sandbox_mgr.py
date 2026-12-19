"""Multi-device RBAC authentication, 2-tier sandbox isolation, and model profile registry."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

_SAFE_ID_RX = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")

def _hash_token(token: str, salt: str | None = None) -> str:
    s = salt or secrets.token_hex(8)
    dig = hashlib.sha256(f"{s}:{token}".encode("utf-8")).hexdigest()
    return f"sha256${s}${dig}"

def _verify_token(token: str, stored: str) -> bool:
    parts = str(stored or "").split("$")
    if len(parts) == 3 and parts[0] == "sha256":
        cand = _hash_token(token, salt=parts[1])
        return hmac.compare_digest(cand, stored)
    return hmac.compare_digest(str(token), str(stored or ""))

def _valid_id(val: str) -> bool:
    return bool(_SAFE_ID_RX.fullmatch(str(val or "")))

class DeviceAuthManager:
    """Manages per-device Bearer tokens, RBAC (admin vs guest), and sandbox authorization."""

    def __init__(self, agent_dir: Path | str, env_token: str | None = None) -> None:
        self.agent_dir = Path(agent_dir)
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.agent_dir / "devices.json"
        self.env_token = str(env_token) if env_token else None
        self._lock = threading.Lock()
        self._devices: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                devs = raw.get("devices")
                if isinstance(devs, dict):
                    self._devices = devs
            except Exception:
                self._devices = {}
        if self.env_token and "dev_env_admin" not in self._devices:
            self._devices["dev_env_admin"] = {
                "device_id": "dev_env_admin",
                "label": "Env Admin Token",
                "token_sha256": _hash_token(self.env_token),
                "role": "admin",
                "default_sandbox": "sb_default",
                "allowed_sandboxes": ["*"],
                "allow_host_repo": True,
                "created_at": time.time(),
            }

    def _save_locked(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"devices": self._devices}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    @property
    def auth_enabled(self) -> bool:
        with self._lock:
            return bool(self._devices)

    def create_device(
        self,
        device_id: str,
        label: str,
        role: str = "admin",
        default_sandbox: str = "sb_default",
        allowed_sandboxes: list[str] | None = None,
        token: str | None = None,
        allow_host_repo: bool | None = None,
    ) -> dict[str, Any]:
        if not _valid_id(device_id):
            raise ValueError(f"Invalid device_id: {device_id}")
        role_c = "guest" if str(role).lower() == "guest" else "admin"
        def_sb = str(default_sandbox or "sb_default")
        if not _valid_id(def_sb):
            raise ValueError(f"Invalid default_sandbox: {def_sb}")
        if role_c == "admin":
            allowed = list(allowed_sandboxes) if allowed_sandboxes else ["*"]
            host_ok = True if allow_host_repo is None else bool(allow_host_repo)
        else:
            allowed = [str(s) for s in (allowed_sandboxes or [def_sb]) if s != "*" and _valid_id(str(s))]
            if not allowed:
                allowed = [def_sb]
            host_ok = False
        raw_tok = token or f"amt_{device_id}_{secrets.token_urlsafe(18)}"
        rec = {
            "device_id": device_id,
            "label": str(label or device_id),
            "token_sha256": _hash_token(raw_tok),
            "role": role_c,
            "default_sandbox": def_sb,
            "allowed_sandboxes": allowed,
            "allow_host_repo": host_ok,
            "created_at": time.time(),
        }
        with self._lock:
            self._devices[device_id] = rec
            self._save_locked()
        out = dict(rec)
        out.pop("token_sha256", None)
        out["token"] = raw_tok
        return out

    def revoke_device(self, device_id: str) -> bool:
        with self._lock:
            existed = device_id in self._devices
            if existed:
                del self._devices[device_id]
                self._save_locked()
            return existed

    def list_devices(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for did, rec in self._devices.items():
                c = dict(rec)
                c["device_id"] = did
                c.pop("token_sha256", None)
                out.append(c)
            return out

    def authenticate(self, auth_header: str | None) -> dict[str, Any] | None:
        with self._lock:
            devs = dict(self._devices)
        if not devs:
            return {
                "device_id": "dev_local_open",
                "label": "Localhost Admin",
                "role": "admin",
                "default_sandbox": "sb_default",
                "allowed_sandboxes": ["*"],
                "allow_host_repo": True,
            }
        hdr = str(auth_header or "").strip()
        if not hdr.lower().startswith("bearer "):
            return None
        tok = hdr[7:].strip()
        if not tok:
            return None
        for did, rec in devs.items():
            if _verify_token(tok, str(rec.get("token_sha256", ""))):
                out = dict(rec)
                out["device_id"] = did
                out.pop("token_sha256", None)
                return out
        return None

    @staticmethod
    def authorize_sandbox(device: dict[str, Any], requested_sb: str | None) -> str:
        req = str(requested_sb or "").strip()
        if not req:
            return str(device.get("default_sandbox") or "sb_default")
        if not _valid_id(req):
            raise PermissionError(f"Invalid sandbox id: {req}")
        allowed = device.get("allowed_sandboxes") or []
        if device.get("role") == "admin" and "*" in allowed:
            return req
        if req in allowed:
            return req
        raise PermissionError(f"Device '{device.get('device_id')}' is not authorized for sandbox '{req}'")

    @staticmethod
    def require_admin(device: dict[str, Any]) -> None:
        if str(device.get("role") or "guest") != "admin":
            raise PermissionError("Admin role required")

def _terminate_proc_tree_windows(proc: subprocess.Popen[Any], job_handle: int | None) -> None:
    """Terminate subprocess and all descendants using Windows Job Object + taskkill fallback."""
    if os.name == "nt" and job_handle:
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.TerminateJobObject(ctypes.c_void_p(job_handle), 1)
            k32.CloseHandle(ctypes.c_void_p(job_handle))
            job_handle = None
        except Exception:
            pass
    try:
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            else:
                proc.kill()
    except Exception:
        pass
    finally:
        if os.name == "nt" and job_handle:
            try:
                import ctypes

                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job_handle))
            except Exception:
                pass

def _attach_windows_job(pid: int) -> int | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        PROCESS_SET_QUOTA = 0x0100
        PROCESS_TERMINATE = 0x0001
        ph = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
        if ph:
            k32.AssignProcessToJobObject(job, ph)
            k32.CloseHandle(ph)
        return int(job)
    except Exception:
        return None

class SandboxManager:
    """Manages per-device/project 2-tier isolated sandboxes (Tier 1 native_jail/host_repo, Tier 2 container)."""

    VALID_TIERS = ("native_jail", "host_repo", "container")

    def __init__(
        self,
        agent_dir: Path | str,
        host_allowlist: list[Path | str] | None = None,
    ) -> None:
        self.agent_dir = Path(agent_dir)
        self.root = self.agent_dir / "sandboxes"
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.agent_dir / "sandboxes.json"
        self.host_allowlist = [Path(p).resolve() for p in (host_allowlist or [])]
        self._lock = threading.Lock()
        self._sandboxes: dict[str, dict[str, Any]] = {}
        self._load()

    def _sb_base(self, sb_id: str) -> Path:
        p = self.root / sb_id
        for sub in ("workspace", "states", "tasks", "tmp"):
            (p / sub).mkdir(parents=True, exist_ok=True)
        return p

    def _load(self) -> None:
        if self.registry_path.exists():
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
                sbs = raw.get("sandboxes")
                if isinstance(sbs, dict):
                    self._sandboxes = sbs
            except Exception:
                self._sandboxes = {}
        if "sb_default" not in self._sandboxes:
            self._sandboxes["sb_default"] = {
                "id": "sb_default",
                "label": "Default Workspace",
                "tier": "native_jail",
                "host_path": None,
                "owner_device": "admin",
                "created_at": time.time(),
            }
            self._save_locked()
        for sb_id in list(self._sandboxes.keys()):
            self._sb_base(sb_id)

    def _save_locked(self) -> None:
        tmp = self.registry_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"sandboxes": self._sandboxes}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self.registry_path)

    def _is_host_allowed(self, target: Path) -> bool:
        rt = target.resolve()
        return any(rt == al or rt.is_relative_to(al) for al in self.host_allowlist)

    def create_sandbox(
        self,
        sb_id: str,
        label: str = "",
        tier: str = "native_jail",
        host_path: str | None = None,
        owner_device: str | None = None,
    ) -> dict[str, Any]:
        if not _valid_id(sb_id):
            raise ValueError(f"Invalid sandbox id: {sb_id}")
        tier_c = str(tier or "native_jail").strip().lower()
        if tier_c not in self.VALID_TIERS:
            raise ValueError(f"Invalid sandbox tier: {tier_c}")
        resolved_host: str | None = None
        if tier_c == "host_repo":
            if not host_path:
                raise ValueError("host_path is required for host_repo tier")
            hp = Path(host_path).resolve()
            if not hp.exists() or not hp.is_dir():
                raise ValueError(f"host_path does not exist: {host_path}")
            if not self._is_host_allowed(hp):
                raise PermissionError(f"host_path is outside server allowlist: {hp}")
            resolved_host = str(hp)

        with self._lock:
            if sb_id in self._sandboxes:
                raise ValueError(f"Sandbox already exists: {sb_id}")
            rec = {
                "id": sb_id,
                "label": str(label or sb_id),
                "tier": tier_c,
                "host_path": resolved_host,
                "owner_device": owner_device or "admin",
                "created_at": time.time(),
            }
            self._sandboxes[sb_id] = rec
            self._sb_base(sb_id)
            self._save_locked()
            return dict(rec)

    def get_sandbox(self, sb_id: str) -> dict[str, Any]:
        with self._lock:
            if sb_id in self._sandboxes:
                return dict(self._sandboxes[sb_id])
        if _valid_id(sb_id):
            return self.create_sandbox(sb_id, label=sb_id, tier="native_jail")
        raise KeyError(f"Unknown sandbox: {sb_id}")

    def list_sandboxes(self, device: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        allowed = (device or {}).get("allowed_sandboxes") or ["*"]
        is_admin = (device or {}).get("role", "admin") == "admin"
        with self._lock:
            items = list(self._sandboxes.values())
        out: list[dict[str, Any]] = []
        for rec in items:
            if not (is_admin and "*" in allowed) and rec["id"] not in allowed:
                continue
            item = dict(rec)
            ws = self.workspace_dir(rec["id"])
            item["workspace_exists"] = ws.exists()
            out.append(item)
        return out

    def delete_sandbox(self, sb_id: str, remove_files: bool = True) -> bool:
        if sb_id == "sb_default":
            raise PermissionError("Cannot delete default sandbox 'sb_default'")
        with self._lock:
            if sb_id not in self._sandboxes:
                return False
            del self._sandboxes[sb_id]
            self._save_locked()
        if remove_files:
            sb_dir = self.root / sb_id
            if sb_dir.exists():
                shutil.rmtree(sb_dir, ignore_errors=True)
        return True

    def sandbox_dir(self, sb_id: str) -> Path:
        return self._sb_base(sb_id)

    def workspace_dir(self, sb_id: str) -> Path:
        rec = self.get_sandbox(sb_id)
        if rec.get("tier") == "host_repo" and rec.get("host_path"):
            return Path(rec["host_path"]).resolve()
        return (self._sb_base(sb_id) / "workspace").resolve()

    def states_dir(self, sb_id: str) -> Path:
        return (self._sb_base(sb_id) / "states").resolve()

    def tasks_dir(self, sb_id: str) -> Path:
        return (self._sb_base(sb_id) / "tasks").resolve()

    def tmp_dir(self, sb_id: str) -> Path:
        return (self._sb_base(sb_id) / "tmp").resolve()

    def memory_db_path(self, sb_id: str) -> Path:
        return (self._sb_base(sb_id) / "memory_kg.db").resolve()

    def resolve_path(self, sb_id: str, rel_path: str = ".") -> Path:
        ws = self.workspace_dir(sb_id)
        raw = str(rel_path or ".").strip()
        cand = Path(raw)
        if cand.is_absolute():
            raise PermissionError(f"Absolute path disallowed outside sandbox: {rel_path}")
        resolved = (ws / cand).resolve()
        if resolved != ws and not resolved.is_relative_to(ws):
            raise PermissionError(f"Path traversal blocked outside sandbox '{sb_id}': {rel_path}")
        return resolved

    def _sanitized_env(self, sb_id: str) -> dict[str, str]:
        env = dict(os.environ)
        for bad in ("AMATERASU_TOKEN", "HF_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            env.pop(bad, None)
        tdir = str(self.tmp_dir(sb_id))
        env["TEMP"] = tdir
        env["TMP"] = tdir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        return env

    def run_command(
        self,
        sb_id: str,
        cmd: str,
        cwd_rel: str = ".",
        timeout: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        rec = self.get_sandbox(sb_id)
        tier = rec.get("tier", "native_jail")
        cwd_path = self.resolve_path(sb_id, cwd_rel)
        if not cwd_path.exists() or not cwd_path.is_dir():
            raise FileNotFoundError(f"Working directory does not exist: {cwd_rel}")

        if tier == "container":
            docker = shutil.which("docker")
            if not docker:
                return {
                    "ok": False,
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": "Tier-2 container runtime (docker) unavailable; refusing host fallback",
                    "duration_ms": 0.0,
                    "stopped": False,
                }
            ws = self.workspace_dir(sb_id)
            rel_cwd = cwd_path.relative_to(ws).as_posix()
            c_wd = "/workspace" if rel_cwd in ("", ".") else f"/workspace/{rel_cwd}"
            argv: list[str] | str = [
                docker,
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=128m",
                "--pids-limit",
                "64",
                "--memory",
                "1024m",
                "-v",
                f"{ws}:/workspace",
                "-w",
                c_wd,
                "python:3.12-slim",
                "sh",
                "-c",
                str(cmd),
            ]
            use_shell = False
        else:
            argv = str(cmd)
            use_shell = True

        t0 = time.perf_counter()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen(
            argv,
            shell=use_shell,
            cwd=str(cwd_path),
            env=self._sanitized_env(sb_id),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        job = _attach_windows_job(proc.pid)
        stopped = False
        timed_out = False
        deadline = time.monotonic() + max(1.0, float(timeout))
        while proc.poll() is None:
            if stop_event is not None and stop_event.is_set():
                stopped = True
                _terminate_proc_tree_windows(proc, job)
                job = None
                break
            if time.monotonic() > deadline:
                timed_out = True
                _terminate_proc_tree_windows(proc, job)
                job = None
                break
            time.sleep(0.05)

        try:
            stdout_s, stderr_s = proc.communicate(timeout=3.0)
        except Exception:
            stdout_s, stderr_s = "", ""
        finally:
            if os.name == "nt" and job:
                try:
                    import ctypes

                    ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))
                except Exception:
                    pass

        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        if timed_out and not stderr_s:
            stderr_s = f"Command timed out after {timeout}s"
        if stopped and not stderr_s:
            stderr_s = "Stopped by user request"
        rc = -9 if (stopped or timed_out) else int(proc.returncode or 0)
        return {
            "ok": (rc == 0 and not stopped and not timed_out),
            "exit_code": rc,
            "stdout": (stdout_s or "")[-16000:],
            "stderr": (stderr_s or "")[-8000:],
            "duration_ms": dur,
            "stopped": stopped,
            "timed_out": timed_out,
        }

ENGINE_SPECS: dict[str, dict[str, Any]] = {
    "qwen3.8": {
        "exe_name": "amaterasu.exe",
        "cli_style": "legacy_positional",
        "default_max_ctx": 32768,
        "default_args": [],
        "draft_flags": {".amadf": "--draft", ".amae4": "--draft", ".ama": "--draft"},
        "default_capabilities": ["prewarm", "prewarm_abort", "state_io", "fork", "batch", "park_wake"],
    },
    "qwen4": {
        "exe_name": "amaterasu_qwen4.exe",
        "cli_style": "flag_host_port",
        "default_max_ctx": 131072,
        "default_args": ["--kv-bits", "16", "--kv-resident", "16384", "--draft-k", "4", "--dyn-k", "0.35", "--post-think-temp", "0.15", "--ja-guard", "auto"],
        "draft_flags": {".amadf2": "--dflash", ".amadmtp": "--dflash", ".amamtp": "--mtp"},
        "default_capabilities": ["prewarm", "prewarm_abort", "state_io", "fork", "batch", "park_wake", "tokenize"],
    },
}


def register_engine(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Register or override an engine spec so future models/engines plug in cleanly."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Engine name is required")
    base = {
        "exe_name": f"amaterasu_{key}.exe",
        "cli_style": "flag_host_port",
        "default_max_ctx": 131072,
        "default_args": [],
        "draft_flags": {".amadf2": "--dflash", ".amadmtp": "--dflash", ".amamtp": "--mtp", ".amadf": "--draft"},
        "default_capabilities": ["prewarm", "prewarm_abort", "state_io", "fork", "batch", "park_wake", "tokenize"],
    }
    base.update(spec or {})
    ENGINE_SPECS[key] = base
    return dict(base)


def get_engine_spec(name: str | None) -> dict[str, Any]:
    key = str(name or "qwen3.8").strip().lower()
    if key in ENGINE_SPECS:
        return dict(ENGINE_SPECS[key])
    return {
        "exe_name": f"amaterasu_{key}.exe",
        "cli_style": "flag_host_port",
        "default_max_ctx": 131072,
        "default_args": [],
        "draft_flags": {".amadf2": "--dflash", ".amadmtp": "--dflash", ".amamtp": "--mtp", ".amadf": "--draft"},
        "default_capabilities": ["prewarm", "prewarm_abort", "state_io", "fork", "batch", "park_wake", "tokenize"],
    }


def _infer_engine_for_path(model_path: str | Path) -> str:
    low = Path(str(model_path or "")).name.lower()
    for eng in ENGINE_SPECS:
        if eng != "qwen3.8" and eng in low:
            return eng
    return "qwen3.8"


class ModelProfileManager:
    """Manages exclusive model profiles (e.g. 4-bit hybrid vs Ternary Bonsai 2.5) in models.json."""

    def __init__(
        self,
        agent_dir: Path | str,
        models_dir: Path | str,
        initial_model_path: str | None = None,
        initial_draft_path: str | None = None,
    ) -> None:
        self.agent_dir = Path(agent_dir)
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = Path(models_dir)
        self.path = self.agent_dir / "models.json"
        self._lock = threading.Lock()
        self.active_model = "qwen3.8-27b-i4"
        self.models: dict[str, dict[str, Any]] = {}
        self._load(initial_model_path, initial_draft_path)

    def _load(self, mp: str | None, dp: str | None) -> None:
        loaded = False
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw.get("models"), dict) and raw["models"]:
                    self.models = raw["models"]
                    self.active_model = str(raw.get("active_model") or next(iter(self.models)))
                    loaded = True
            except Exception:
                pass
        if not loaded:
            mp_is_q4 = bool(mp and "qwen4" in Path(mp).name.lower())
            q38_cand = next((self.models_dir / n for n in ("qwen3.8-27b-super-hybrid-v2.ama", "qwen3.8-27b-super-hybrid.ama") if (self.models_dir / n).exists()), self.models_dir / "qwen3.8-27b-super-hybrid.ama")
            def_mp = str(q38_cand if (mp_is_q4 or not mp) else mp)
            def_dp = "" if mp_is_q4 else str(dp or "")
            dr_type = "dflash2" if def_dp.lower().endswith(".amadf") else ("eagle4" if def_dp.lower().endswith(".amae4") else ("ama_draft" if def_dp.lower().endswith(".ama") else "none"))
            bonsai_dp = self.models_dir / "orcabonsai-2.5-27b-dflash2-i4.amadf"
            self.models = {
                "qwen3.8-27b-i4": {
                    "label": "Qwen3.8-27B Super Hybrid (4-bit/FP8)",
                    "model_path": def_mp,
                    "draft_path": def_dp,
                    "draft_type": dr_type,
                    "quant": "4-bit+FP8",
                    "vram_est_gb": 17.9,
                    "max_ctx": 32768,
                    "engine": "qwen3.8",
                },
                "bonsai-2.5-27b": {
                    "label": "OrcaBonsai 2.5 27B Uncensored (Ternary 1.75-bit)",
                    "model_path": str(self.models_dir / "orcabonsai-2.5-27b-uncensored.ama"),
                    "draft_path": str(bonsai_dp) if bonsai_dp.exists() else "",
                    "draft_type": "dflash2" if bonsai_dp.exists() else "none",
                    "quant": "ternary-t175-g128",
                    "vram_est_gb": 9.2 if bonsai_dp.exists() else 8.0,
                    "max_ctx": 32768,
                    "engine": "qwen3.8",
                    "ablate_alpha": 1.0,
                },
            }
            self.active_model = "qwen3.8-27b-i4"

        for cfg in self.models.values():
            eng = str(cfg.get("engine") or _infer_engine_for_path(cfg.get("model_path", ""))).strip().lower()
            cfg["engine"] = eng
            cfg.setdefault("max_ctx", get_engine_spec(eng)["default_max_ctx"])

        ple_def = self.models_dir / "qwen4-35b-a3b-int4-gptq.amaple"
        ple_s = str(ple_def) if ple_def.exists() else ""
        mtp_base = self.models_dir / "qwen4-35b-a3b.amamtp"
        mtp_lora = self.models_dir / "qwen4-35b-a3b-ja-lora-r32-mtp1l-1207.amamtp"
        hq_mp = self.models_dir / "qwen4-35b-a3b-hq-fast.ama"
        if hq_mp.exists() or (mp and Path(mp).name.lower() == "qwen4-35b-a3b-hq-fast.ama"):
            use_dp = str(mtp_base) if mtp_base.exists() else str(dp or "")
            self.models["qwen4-35b-a3b-hq-fast"] = {
                "label": "Qwen4-35B-A3B HQ-Fast (128K / kv16)",
                "model_path": str(mp if (mp and Path(mp).name.lower() == "qwen4-35b-a3b-hq-fast.ama") else hq_mp),
                "ple_path": ple_s,
                "draft_path": use_dp,
                "draft_type": "mtp" if use_dp else "none",
                "quant": "INT4+FP8 (kv16)",
                "vram_est_gb": 22.41,
                "max_ctx": 131072,
                "engine": "qwen4",
            }
        lora_mp = self.models_dir / "qwen4-35b-a3b-ja-lora-r32-clean-hq-fast.ama"
        if lora_mp.exists() or (mp and Path(mp).name.lower() == "qwen4-35b-a3b-ja-lora-r32-clean-hq-fast.ama"):
            use_dp_l = str(mtp_lora) if mtp_lora.exists() else (str(mtp_base) if mtp_base.exists() else "")
            self.models["qwen4-35b-a3b-ja-lora-r32"] = {
                "label": "Qwen4-35B-A3B JA-LoRA r32 Clean (128K)",
                "model_path": str(mp if (mp and Path(mp).name.lower() == "qwen4-35b-a3b-ja-lora-r32-clean-hq-fast.ama") else lora_mp),
                "ple_path": ple_s,
                "draft_path": use_dp_l,
                "draft_type": "mtp" if use_dp_l else "none",
                "quant": "INT4+FP8 Clean JA-LoRA",
                "vram_est_gb": 22.41,
                "max_ctx": 131072,
                "engine": "qwen4",
            }
        no4_mp = self.models_dir / "qwen4-35b-a3b-ja-lora-r32-hq-fast-no4moe.ama"
        if no4_mp.exists() or (mp and Path(mp).name.lower() == "qwen4-35b-a3b-ja-lora-r32-hq-fast-no4moe.ama"):
            use_dp_n = str(mtp_lora) if mtp_lora.exists() else (str(mtp_base) if mtp_base.exists() else "")
            self.models["qwen4-35b-a3b-ja-fast-no4moe"] = {
                "label": "Qwen4-35B-A3B Fast-JP (no4moe / 128K)",
                "model_path": str(mp if (mp and Path(mp).name.lower() == "qwen4-35b-a3b-ja-lora-r32-hq-fast-no4moe.ama") else no4_mp),
                "ple_path": ple_s,
                "draft_path": use_dp_n,
                "draft_type": "mtp" if use_dp_n else "none",
                "quant": "INT4 All-MoE Fast (kv16)",
                "vram_est_gb": 21.0,
                "max_ctx": 131072,
                "engine": "qwen4",
            }

        if self.models_dir.exists():
            known_names = {Path(str(c.get("model_path", ""))).name.lower() for c in self.models.values() if c.get("model_path")}
            for ama_fp in sorted(self.models_dir.glob("*.ama")):
                if ama_fp.name.lower() in known_names:
                    continue
                manifest_p = ama_fp.with_suffix(".model.json")
                meta: dict[str, Any] = {}
                if manifest_p.exists():
                    try:
                        raw_m = json.loads(manifest_p.read_text(encoding="utf-8"))
                        if isinstance(raw_m, dict):
                            meta = raw_m
                    except Exception:
                        meta = {}
                eng = str(meta.get("engine") or _infer_engine_for_path(ama_fp)).strip().lower()
                spec = get_engine_spec(eng)
                mid = str(meta.get("id") or ama_fp.stem.lower())
                if mid in self.models:
                    continue
                dp_auto = str(meta.get("draft_path") or "")
                if not dp_auto:
                    for ext in (".amadmtp", ".amadf2", ".amamtp", ".amadf"):
                        cand_d = ama_fp.with_suffix(ext)
                        if cand_d.exists():
                            dp_auto = str(cand_d)
                            break
                ple_auto = str(meta.get("ple_path") or "")
                if not ple_auto and ama_fp.with_suffix(".amaple").exists():
                    ple_auto = str(ama_fp.with_suffix(".amaple"))
                dr_t = str(meta.get("draft_type") or ("dflash2" if dp_auto.lower().endswith((".amadf", ".amadf2", ".amadmtp")) else ("mtp" if dp_auto.lower().endswith(".amamtp") else "none")))
                entry = {
                    "label": str(meta.get("label") or ama_fp.stem),
                    "model_path": str(ama_fp),
                    "draft_path": dp_auto,
                    "draft_type": dr_t,
                    "quant": str(meta.get("quant") or "auto"),
                    "vram_est_gb": float(meta.get("vram_est_gb") or 0.0),
                    "max_ctx": int(meta.get("max_ctx") or spec["default_max_ctx"]),
                    "engine": eng,
                }
                if ple_auto:
                    entry["ple_path"] = ple_auto
                for extra_k in ("exe_name", "cli_style", "extra_args", "ablate_alpha"):
                    if extra_k in meta:
                        entry[extra_k] = meta[extra_k]
                self.models[mid] = entry

        if mp:
            mp_res = str(Path(mp).resolve())
            mp_name = Path(mp).name.lower()
            matched_id = None
            for mid, cfg in self.models.items():
                cmp_p = str(cfg.get("model_path", ""))
                try:
                    if cmp_p and str(Path(cmp_p).resolve()) == mp_res:
                        matched_id = mid
                        break
                except Exception:
                    pass
                if cmp_p and Path(cmp_p).name.lower() == mp_name:
                    matched_id = mid
                    break
            if matched_id:
                self.active_model = matched_id
        self._save_locked()

    def _save_locked(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"active_model": self.active_model, "models": self.models}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def list_models(self) -> list[dict[str, Any]]:
        pref = {
            "qwen4-35b-a3b-hq-fast": 0,
            "qwen4-35b-a3b-ja-fast-no4moe": 1,
            "qwen4-35b-a3b-ja-lora-r32": 2,
            "qwen3.8-27b-i4": 3,
            "bonsai-2.5-27b": 4,
        }
        with self._lock:
            out = []
            for mid, cfg in sorted(self.models.items(), key=lambda kv: (pref.get(kv[0], 99), kv[0])):
                mp = Path(str(cfg.get("model_path", "")))
                out.append({
                    "id": mid,
                    "object": "model",
                    "label": cfg.get("label", mid),
                    "active": (mid == self.active_model),
                    "quant": cfg.get("quant", "unknown"),
                    "drafter": cfg.get("draft_type", "none"),
                    "available": mp.exists(),
                    "vram_est_gb": cfg.get("vram_est_gb", 0.0),
                    "max_ctx": cfg.get("max_ctx", 32768),
                    "engine": cfg.get("engine", "qwen3.8"),
                })
            return out

    def get_active(self) -> tuple[str, dict[str, Any]]:
        with self._lock:
            return self.active_model, dict(self.models.get(self.active_model, {}))

    def register_model(self, model_id: str, cfg: dict[str, Any], activate: bool = False) -> dict[str, Any]:
        """Register or update a model profile at runtime (persisted to models.json)."""
        mid = str(model_id or "").strip()
        if not mid:
            raise ValueError("model_id is required")
        with self._lock:
            entry = dict(cfg or {})
            eng = str(entry.get("engine") or _infer_engine_for_path(entry.get("model_path", ""))).strip().lower()
            entry["engine"] = eng
            entry.setdefault("label", mid)
            entry.setdefault("max_ctx", get_engine_spec(eng)["default_max_ctx"])
            entry.setdefault("draft_type", "none")
            self.models[mid] = entry
            if activate:
                self.active_model = mid
            self._save_locked()
            return dict(entry)

    def set_active(self, model_id: str) -> dict[str, Any]:
        req = str(model_id or "").strip()
        with self._lock:
            resolved = req if req in self.models else None
            if resolved is None and req:
                low = req.lower()
                for mid, cfg in self.models.items():
                    mp = Path(str(cfg.get("model_path", "")))
                    lbl = str(cfg.get("label", "")).strip().lower()
                    if low in (mid.lower(), lbl, mp.stem.lower(), mp.name.lower()):
                        resolved = mid
                        break
            if resolved is None:
                raise KeyError(f"Unknown model profile: {model_id}")
            cfg = dict(self.models[resolved])
            self.active_model = resolved
            self._save_locked()
            return cfg
