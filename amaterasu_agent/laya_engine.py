"""CPU-Resident Jev-Compatible Laya System-One Engine (ONNX mmBERT + Calibrated Fallback)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

_ASCII_RX = re.compile(r"[a-z0-9_+#.-]{2,}")
_CJK_SEQ_RX = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")

_DEFAULT_LAYA_DIR = Path(__file__).resolve().parent.parent / "workspace" / "models" / "laya"
_LOCAL_PYDEPS_DIR = Path(__file__).resolve().parent.parent / "workspace" / "pydeps"

def _ensure_local_pydeps() -> None:
    """Append workspace/pydeps to sys.path when present without overriding system packages."""
    if _LOCAL_PYDEPS_DIR.is_dir():
        p_str = str(_LOCAL_PYDEPS_DIR)
        if p_str not in sys.path:
            sys.path.append(p_str)

def _extract_terms(text: str) -> list[str]:
    low = str(text or "").lower()
    terms = _ASCII_RX.findall(low)
    for seq in _CJK_SEQ_RX.findall(low):
        terms.append(seq)
        for i in range(max(0, len(seq) - 1)):
            terms.append(seq[i : i + 2])
    return terms

def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(max(-30.0, min(30.0, v - m))) for v in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]

def download_laya_onnx(
    target_dir: Path | str | None = None,
    repo_id: str = "onnx-community/laya-multilingual-ONNX",
    quantized: bool = True,
) -> dict[str, Any]:
    """Download open-weights Laya multilingual ONNX + tokenizer to target_dir."""
    out_dir = Path(target_dir or _DEFAULT_LAYA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        return {"ok": False, "error": f"huggingface_hub unavailable: {exc}", "dir": str(out_dir)}

    model_files = (
        ("onnx/model_fp16.onnx", "onnx/model_fp16.onnx_data")
        if quantized
        else ("onnx/model.onnx", "onnx/model.onnx_data")
    )
    downloaded: dict[str, str] = {}
    try:
        for fname in (*model_files, "tokenizer.json", "tokenizer_config.json", "config.json"):
            local_p = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                local_dir=str(out_dir),
            )
            downloaded[fname] = local_p
        return {"ok": True, "repo_id": repo_id, "dir": str(out_dir), "files": downloaded}
    except Exception as exc:
        return {"ok": False, "repo_id": repo_id, "dir": str(out_dir), "error": str(exc)}

class LayaSystemOne:
    """Single-pass non-autoregressive System-1 decision model (Laya ONNX + calibrated fallback)."""

    def __init__(self, model_dir: Path | str | None = None, auto_load: bool = True) -> None:
        env_dir = os.environ.get("AMATERASU_LAYA_DIR", "").strip()
        self.model_dir = Path(model_dir or env_dir or _DEFAULT_LAYA_DIR)
        self._session: Any = None
        self._tokenizer: Any = None
        self._tok_kind: str = ""
        self._laya_cfg: dict[str, Any] = {}
        self._tok_cfg: dict[str, Any] = {}
        self._backend: str = "laya_calibrated_fallback"
        if auto_load:
            self.try_load_onnx()

    @property
    def is_onnx_ready(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    @property
    def backend(self) -> str:
        return self._backend

    def status(self) -> dict[str, Any]:
        return {
            "backend": self._backend,
            "onnx_ready": self.is_onnx_ready,
            "model_dir": str(self.model_dir),
        }

    def try_load_onnx(self) -> bool:
        _ensure_local_pydeps()
        if not self.model_dir.exists():
            return False
        onnx_path: Path | None = None
        for rel in (
            "onnx/model_quantized.onnx",
            "model_quantized.onnx",
            "onnx/model_fp16.onnx",
            "model_fp16.onnx",
            "onnx/model.onnx",
            "model.onnx",
        ):
            cand = self.model_dir / rel
            if cand.exists():
                onnx_path = cand
                break
        if onnx_path is None:
            return False

        tok_file = self.model_dir / "tokenizer.json"
        if not tok_file.exists():
            return False

        try:
            import onnxruntime as ort
        except Exception:
            return False

        tok = None
        tok_kind = ""
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(tok_file))
            tok_kind = "tokenizers"
        except Exception:
            try:
                from transformers import AutoTokenizer  # type: ignore

                tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
                tok_kind = "transformers"
            except Exception:
                return False

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4) // 4))
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tokenizer = tok
            self._tok_kind = tok_kind
            cfg_file = self.model_dir / "config.json"
            if cfg_file.exists():
                try:
                    raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    self._laya_cfg = dict(raw_cfg.get("laya") or {})
                except Exception:
                    self._laya_cfg = {}
            tok_cfg_file = self.model_dir / "tokenizer_config.json"
            if tok_cfg_file.exists():
                try:
                    self._tok_cfg = dict(json.loads(tok_cfg_file.read_text(encoding="utf-8")))
                except Exception:
                    self._tok_cfg = {}
            self._backend = "laya_onnx"
            return True
        except Exception:
            self._session = None
            self._tokenizer = None
            self._tok_kind = ""
            self._laya_cfg = {}
            self._tok_cfg = {}
            self._backend = "laya_calibrated_fallback"
            return False

    def _encode(self, text: str) -> list[int]:
        if self._tok_kind == "tokenizers":
            return list(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return list(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    def _special_ids(self) -> tuple[int, int, int]:
        if self._tok_kind == "tokenizers":
            vocab = self._tokenizer.get_vocab()

            def pick(keys: tuple[Any, ...], default: int) -> int:
                for k in keys:
                    if isinstance(k, str) and k in vocab:
                        return int(vocab[k])
                return default

            cls_id = pick(
                (self._tok_cfg.get("cls_token"), "[CLS]", "<bos>", self._tok_cfg.get("bos_token"), "<s>"),
                2,
            )
            sep_id = pick(
                (self._tok_cfg.get("sep_token"), "[SEP]", "<eos>", self._tok_cfg.get("eos_token"), "</s>"),
                1,
            )
            mask_id = pick(
                (self._tok_cfg.get("mask_token"), "[MASK]", "<mask>"),
                4,
            )
            return cls_id, sep_id, mask_id
        return (
            int(getattr(self._tokenizer, "cls_token_id", 2) or 2),
            int(getattr(self._tokenizer, "sep_token_id", 1) or 1),
            int(getattr(self._tokenizer, "mask_token_id", 4) or 4),
        )

    def _run_onnx(
        self, qtype: int, prompt: str, options: list[str], state: str
    ) -> list[float] | None:
        if not self.is_onnx_ready:
            return None
        try:
            import numpy as np

            cls_id, sep_id, mask_id = self._special_ids()
            max_len = int(self._laya_cfg.get("max_len", 1024))
            head_max_len = int(self._laya_cfg.get("head_max_len", 256))
            max_opt_tok = int(self._laya_cfg.get("max_option_tokens", 48))

            head_ids = self._encode(prompt)[:head_max_len]
            opt_ids: list[int] = []
            markers: list[int] = []
            base = 1 + len(head_ids) + 1
            for opt in options:
                markers.append(base + len(opt_ids))
                opt_ids.append(mask_id)
                opt_ids.extend(self._encode(f" {opt}")[:max_opt_tok])
            prefix = [cls_id] + head_ids + [sep_id] + opt_ids + [sep_id]
            state_budget = max(32, max_len - len(prefix) - 1)
            state_ids = self._encode(state)[:state_budget]
            ids = prefix + state_ids + [sep_id]

            feeds = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
                "marker_pos": np.array([markers], dtype=np.int64),
                "marker_mask": np.ones((1, len(markers)), dtype=bool),
                "qtype": np.array([qtype], dtype=np.int64),
            }
            out = self._session.run(None, feeds)
            raw = out[0][0][: len(options)]
            temps = self._laya_cfg.get("temperature") or [1.0, 1.0, 1.0]
            temp = float(temps[qtype]) if qtype < len(temps) else 1.0
            clamp = self._laya_cfg.get("temperature_clamp") or [0.5, 5.0]
            temp = max(float(clamp[0]), min(float(clamp[1]), temp))
            return [float(x) / temp for x in raw]
        except Exception:
            return None

    def predict_choice(
        self,
        state: str,
        instructions: str,
        criteria: dict[str, str] | list[str],
    ) -> dict[str, Any]:
        """Jev/Laya choice primitive returning calibrated probabilities over named options."""
        t0 = time.perf_counter()
        if isinstance(criteria, list):
            crit_map = {str(k): str(k) for k in criteria}
        else:
            crit_map = {str(k): str(v) for k, v in criteria.items()}
        labels = list(crit_map.keys())
        opt_texts = [f"{k}: {v}" if v and v != k else k for k, v in crit_map.items()]

        logits = self._run_onnx(0, f"choice question: {instructions}", opt_texts, state)
        used_backend = self._backend
        if logits is None:
            used_backend = "laya_calibrated_fallback"
            st_terms = set(_extract_terms(state))
            inst_terms = set(_extract_terms(instructions))
            logits = []
            for label, desc in crit_map.items():
                cand_terms = set(_extract_terms(f"{label} {desc}"))
                overlap_s = len(st_terms & cand_terms)
                overlap_i = len(inst_terms & cand_terms)
                exact_hit = 1.5 if label.lower() in state.lower() else 0.0
                norm_d = max(1.0, math.sqrt(len(cand_terms)))
                score = (1.6 * overlap_s + 0.5 * overlap_i) / norm_d + exact_hit
                logits.append(score)

        probs = _softmax(logits)
        prob_map = {lbl: round(p, 4) for lbl, p in zip(labels, probs)}
        best_idx = max(range(len(labels)), key=lambda i: probs[i]) if labels else 0
        best_lbl = labels[best_idx] if labels else ""
        conf = probs[best_idx] if probs else 0.0
        return {
            "type": "choice",
            "choice": best_lbl,
            "probabilities": prob_map,
            "confidence": round(conf, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "backend": used_backend,
        }

    def predict_noul(self, state: str, instructions: str) -> dict[str, Any]:
        """Jev/Laya boolean calibrated yes/no judgment primitive."""
        t0 = time.perf_counter()
        logits = self._run_onnx(2, f"noul question: {instructions}", ["false", "true"], state)
        used_backend = self._backend
        if logits is not None and len(logits) >= 2:
            probs = _softmax(logits[:2])
            p_true = probs[1]
        else:
            used_backend = "laya_calibrated_fallback"
            st_terms = set(_extract_terms(state))
            inst_terms = set(_extract_terms(instructions))
            overlap = len(st_terms & inst_terms) / max(1.0, math.sqrt(len(inst_terms) + 1.0))
            has_digits = 0.65 if re.search(r"\d", state) else 0.0
            has_cfg = 0.85 if re.search(r"(?:=|:=|:|<=|>=|->|\.py|\.cu|\.cpp|\.json|を.+に)", state) else 0.0
            has_ent = 0.55 if re.search(r"\b[A-Z][a-zA-Z0-9_]{2,}\b|`[^`]+`", state) else 0.0
            is_ephem = (
                -1.35
                if re.fullmatch(r"\s*(?:ok|hello|hi|thanks|thank you|こんにちは|了解|ありがとう|なるほど)[!！。.\s]*", state.lower())
                else 0.0
            )
            len_bonus = 0.25 if len(state.strip()) >= 16 else -0.60
            raw = -0.35 + 1.15 * overlap + has_digits + has_cfg + has_ent + is_ephem + len_bonus
            p_true = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw))))

        return {
            "type": "noul",
            "noul": round(p_true, 4),
            "answer": bool(p_true >= 0.5),
            "confidence": round(max(p_true, 1.0 - p_true), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "backend": used_backend,
        }

    def predict_score(self, state: str, instructions: str) -> dict[str, Any]:
        """Jev/Laya scalar [0, 1] salience/relevance score primitive."""
        t0 = time.perf_counter()
        logits = self._run_onnx(1, f"score question: {instructions}", ["low", "medium", "high"], state)
        used_backend = self._backend
        if logits is not None and len(logits) >= 3:
            probs = _softmax(logits[:3])
            score = 0.0 * probs[0] + 0.5 * probs[1] + 1.0 * probs[2]
            conf = max(probs)
        else:
            used_backend = "laya_calibrated_fallback"
            res = self.predict_noul(state, instructions)
            score = float(res["noul"])
            conf = float(res["confidence"])
        return {
            "type": "score",
            "score": round(score, 4),
            "confidence": round(conf, 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "backend": used_backend,
        }
