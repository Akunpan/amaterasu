# -*- coding: utf-8 -*-
from __future__ import annotations
import codecs, ctypes, importlib.util, json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import numpy as np
import sys as _sys; from pathlib import Path as _P; _q4d = str(_P(__file__).resolve().parent)
if _q4d not in _sys.path: _sys.path.insert(0, _q4d)
from _q4_common import load_qwen4_dll
QWEN4_DIR = Path(__file__).resolve().parent
ROOT_DIR = QWEN4_DIR.parent
BIN_DIR = ROOT_DIR / "workspace" / "bin"
HF_CACHE_DIR = ROOT_DIR / "workspace" / "hf_cache"
for _p in (str(ROOT_DIR), str(QWEN4_DIR)):
    if _p not in sys.path: sys.path.insert(0, _p)
from amaterasu_portable import _bpe_bd  # noqa: E402
from qwen4_gptq import Qwen4FastTokenizer  # noqa: E402
DEFAULT_SNAPSHOT = (HF_CACHE_DIR / "hub" / "models--Qwen--Qwen4-35B-A3B" / "snapshots" / "849378c8db0d4537b7c6731738147378729d8920")

class Qwen4ServingTokenizer:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.fast = Qwen4FastTokenizer(self.model_dir)
        tok_json = self.model_dir / "tokenizer-compat" / "tokenizer.json"
        if not tok_json.exists(): tok_json = self.model_dir / "tokenizer.json"
        tj = json.loads(tok_json.read_text(encoding="utf-8"))
        bd = _bpe_bd()
        self.id_to_bytes: dict[int, bytes] = {}
        vocab = tj.get("model", {}).get("vocab", {})
        for ks, tid in vocab.items():
            b = bytes(bd[c] for c in ks) if all(c in bd for c in ks) else ks.encode("utf-8")
            self.id_to_bytes[int(tid)] = b
        self.special_to_id: dict[str, int] = {}
        for ad in tj.get("added_tokens", []):
            content = ad.get("content", "")
            tid = int(ad.get("id", -1))
            if content and tid >= 0:
                self.special_to_id[content] = tid
                self.id_to_bytes[tid] = content.encode("utf-8")
        self.stop_ids = {tid for s in ("<|im_end|>", "<|endoftext|>") if (tid := self.special_to_id.get(s)) is not None}
        if not self.stop_ids: self.stop_ids = {248046, 248044}
        enc_path = self.model_dir / "encoding_qwen4.py"
        spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
        if spec is None or spec.loader is None: raise RuntimeError(f"Failed to load {enc_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = mod
        spec.loader.exec_module(mod)
        self.chat_encoder = mod.Qwen4ChatEncoder(self)
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text: return []
        if allow_special: raw = self.fast.enc.encode(text, allowed_special="all")
        else: raw = self.fast.enc.encode(text, allowed_special=set(), disallowed_special=())
        if self.fast.rank_to_id is not None:
            r2i = self.fast.rank_to_id
            sp_map = self.fast.special_id_remap
            return [sp_map.get(x, r2i.get(x, x)) for x in raw]
        return list(raw)
    def render_chat_ids(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        re_val = reasoning_effort if reasoning_effort in ("xhigh", "high", "low", "off") else None
        eff_et = enable_thinking
        if re_val == "off": eff_et = False
        elif re_val in ("low", "high", "xhigh"): eff_et = True
        return self.chat_encoder.render_tokens(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=eff_et,
            reasoning_effort=re_val,
        )

class Qwen4GenDLL:
    def __init__(self, ama_path: Path, ple_path: Path | None, kv_bits: int, max_ctx: int, mtp_path: Path | None = None):
        dll_path = BIN_DIR / "amaterasu_qwen4.dll"
        if hasattr(os, "add_dll_directory"): os.add_dll_directory(str(BIN_DIR))
        lib = load_qwen4_dll(str(dll_path))
        self.lib = lib
        self.lock = threading.Lock()
        self.has_mtp = bool(mtp_path and Path(mtp_path).exists())
        ok = lib.qwen4_init_ex(
            str(ama_path).encode("utf-8"),
            str(ple_path).encode("utf-8") if ple_path else None,
            str(mtp_path).encode("utf-8") if self.has_mtp else None,
            int(kv_bits),
            int(max_ctx),
        )
        if ok != 1: raise RuntimeError(f"qwen4_init_ex failed for {ama_path}")
        arr = (ctypes.c_int32 * 12)()
        assert lib.qwen4_get_info(arr) == 1
        self.vocab_size = int(arr[2])
        self.max_ctx = int(arr[3])
        self.vram_gb = float(arr[9]) / 1024.0
        self.logits_buf = np.empty(self.vocab_size, dtype=np.float32)
        self.logits_ptr = self.logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._one_tok = (ctypes.c_int32 * 1)()
        self._out_tok = (ctypes.c_int32 * 1)()
        self._spec_toks = (ctypes.c_int32 * 16)()
        self._spec_n = (ctypes.c_int32 * 1)()
    def reset(self):
        self.lib.qwen4_reset()
    def prefill(self, ids: list[int]) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int32)
        n = len(ids)
        rc = self.lib.qwen4_forward_logits(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n, n - 1, self.logits_ptr)
        if rc != n: raise RuntimeError(f"qwen4_forward_logits prefill failed: rc={rc}, n={n}")
        return self.logits_buf
    def step(self, tok_id: int) -> np.ndarray:
        one = np.array([tok_id], dtype=np.int32)
        rc = self.lib.qwen4_forward_logits(one.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), 1, 0, self.logits_ptr)
        if rc != 1: raise RuntimeError(f"qwen4_forward_logits step failed: rc={rc}")
        return self.logits_buf
    def prefill_greedy(self, ids: list[int], rp: float) -> int:
        arr = np.asarray(ids, dtype=np.int32)
        n = len(ids)
        rc = self.lib.qwen4_forward_greedy(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n, ctypes.c_float(rp), self._out_tok)
        if rc != n: raise RuntimeError(f"qwen4_forward_greedy prefill failed: rc={rc}, n={n}")
        return int(self._out_tok[0])
    def step_greedy(self, tok_id: int, rp: float) -> int:
        self._one_tok[0] = tok_id
        rc = self.lib.qwen4_forward_greedy(self._one_tok, 1, ctypes.c_float(rp), self._out_tok)
        if rc != 1: raise RuntimeError(f"qwen4_forward_greedy step failed: rc={rc}")
        return int(self._out_tok[0])
    def prefill_spec(self, ids: list[int], rp: float) -> int:
        arr = np.asarray(ids, dtype=np.int32)
        n = len(ids)
        rc = self.lib.qwen4_prefill_spec(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), n, ctypes.c_float(rp), self._out_tok)
        if rc != n: raise RuntimeError(f"qwen4_prefill_spec failed: rc={rc}, n={n}")
        return int(self._out_tok[0])
    def step_spec(self, last_tok: int, draft_k: int, rp: float, verify_eps: float) -> list[int]:
        rc = self.lib.qwen4_step_spec(int(last_tok), int(draft_k), ctypes.c_float(rp), ctypes.c_float(verify_eps), self._spec_toks, self._spec_n)
        if rc < 0: raise RuntimeError(f"qwen4_step_spec failed: rc={rc}")
        n = int(self._spec_n[0])
        return [int(self._spec_toks[i]) for i in range(n)]
    def close(self):
        self.lib.qwen4_shutdown()

def _sample_next(logits: np.ndarray, seen_ids: set[int], temperature: float, top_p: float, rp: float) -> int:
    if rp != 1.0 and seen_ids:
        u = np.fromiter(seen_ids, dtype=np.int32)
        v = logits[u]
        logits[u] = np.where(v < 0.0, v * rp, v / rp)
    if temperature <= 0.0: return int(np.argmax(logits))
    scaled = (logits - float(np.max(logits))) / float(temperature)
    probs = np.exp(scaled, dtype=np.float32)
    probs /= float(np.sum(probs))
    if 0.0 < top_p < 1.0:
        order = np.argsort(-probs)
        sp = probs[order]
        csum = np.cumsum(sp)
        cut = int(np.searchsorted(csum, top_p, side="right")) + 1
        keep = order[:max(1, cut)]
        kp = probs[keep]
        kp = kp / float(np.sum(kp))
        return int(np.random.choice(keep, p=kp))
    return int(np.random.choice(len(probs), p=probs))

def run_server(args):
    ama_path = Path(args.ama)
    ple_path = Path(args.ple) if args.ple else None
    mtp_path = Path(args.mtp) if getattr(args, "mtp", None) else None
    draft_k = int(getattr(args, "draft_k", 3) or 0)
    verify_eps = float(getattr(args, "verify_eps", 0.0) or 0.0)
    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_SNAPSHOT
    model_name = args.model_name or ama_path.stem
    print(f"[QWEN4 SERVE] Loading tokenizer from {model_dir} ...", flush=True)
    tok = Qwen4ServingTokenizer(model_dir)
    print(f"[QWEN4 SERVE] Initializing {ama_path.name} (kv_bits={args.kv_bits}, max_ctx={args.max_ctx}, mtp={mtp_path.name if mtp_path else 'none'}) ...", flush=True)
    eng = Qwen4GenDLL(ama_path, ple_path, int(args.kv_bits), int(args.max_ctx), mtp_path)
    print(f"[QWEN4 SERVE] Ready on http://{args.host}:{args.port}/v1 (VRAM={eng.vram_gb:.2f} GB, max_ctx={eng.max_ctx})", flush=True)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format, *a):
            return
        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        def do_GET(self):
            if self.path == "/health":
                return self._send_json(200, {"status": "ok", "model": model_name, "max_ctx": eng.max_ctx})
            if self.path.startswith("/v1/models"):
                return self._send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            return self._send_json(404, {"error": "not found"})
        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"): return self._send_json(404, {"error": "not found"})
            clen = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            msgs = req.get("messages") or []
            tools = req.get("tools")
            et = req.get("enable_thinking", None)
            re_lvl = str(req.get("reasoning_effort") or "").strip().lower() or None
            if re_lvl == "none": re_lvl = "off"
            elif re_lvl == "medium": re_lvl = "high"
            temp = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 1.0))
            rp = float(req.get("repetition_penalty", 1.0 if et else 1.05))
            stream = bool(req.get("stream", False))
            prompt_ids = tok.render_chat_ids(msgs, tools=tools, enable_thinking=et, reasoning_effort=re_lvl)
            max_avail = max(1, eng.max_ctx - len(prompt_ids) - 1)
            max_tokens = min(max_avail, max(1, int(req.get("max_tokens", 4096))))
            cid = f"chatcmpl-q4-{int(time.time()*1000)}"
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
            def _emit_sse(obj: dict):
                line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
            with eng.lock:
                eng.reset()
                t0 = time.perf_counter()
                use_spec = (temp <= 0.0 and eng.has_mtp and draft_k > 0)
                use_gpu_greedy = (temp <= 0.0 and not use_spec)
                req_eps = float(req.get("verify_eps", verify_eps))
                spec_steps = 0
                spec_toks = 0
                if use_spec:
                    nxt = eng.prefill_spec(prompt_ids, rp)
                    logits = None
                    seen = None
                elif use_gpu_greedy:
                    nxt = eng.prefill_greedy(prompt_ids, rp)
                    logits = None
                    seen = None
                else:
                    logits = eng.prefill(prompt_ids)
                    seen = set(prompt_ids)
                    nxt = -1
                t_pf = time.perf_counter()
                utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                out_pieces: list[str] = []
                finish_reason = "length"
                n_gen = 0
                if use_spec:
                    cur_toks = [nxt]
                    while n_gen < max_tokens:
                        stopped = False
                        for tk_i in cur_toks:
                            if tk_i in tok.stop_ids:
                                finish_reason = "stop"
                                stopped = True
                                break
                            n_gen += 1
                            nxt = tk_i
                            piece = utf8_dec.decode(tok.id_to_bytes.get(tk_i, b""), final=False)
                            if piece:
                                if stream:
                                    _emit_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                    })
                                else: out_pieces.append(piece)
                            if n_gen >= max_tokens:
                                finish_reason = "length"
                                stopped = True
                                break
                        if stopped: break
                        eff_k = min(draft_k, max(0, max_tokens - n_gen - 1))
                        cur_toks = eng.step_spec(nxt, eff_k, rp, req_eps)
                        spec_steps += 1
                        spec_toks += len(cur_toks)
                else:
                    for step_i in range(max_tokens):
                        if not use_gpu_greedy: nxt = _sample_next(logits, seen, temp, top_p, rp)
                        if nxt in tok.stop_ids:
                            finish_reason = "stop"
                            break
                        n_gen += 1
                        if seen is not None: seen.add(nxt)
                        piece = utf8_dec.decode(tok.id_to_bytes.get(nxt, b""), final=False)
                        if piece:
                            if stream:
                                _emit_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                                })
                            else: out_pieces.append(piece)
                        if step_i + 1 >= max_tokens:
                            finish_reason = "length"
                            break
                        if use_gpu_greedy: nxt = eng.step_greedy(nxt, rp)
                        else: logits = eng.step(nxt)
                tail = utf8_dec.decode(b"", final=True)
                if tail:
                    if stream:
                        _emit_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                        })
                    else: out_pieces.append(tail)
                t1 = time.perf_counter()
                usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": max(1, n_gen), "total_tokens": len(prompt_ids) + n_gen}
                if stream:
                    _emit_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    })
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    return self._send_json(200, {
                        "id": cid,
                        "object": "chat.completion",
                        "model": model_name,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out_pieces)}, "finish_reason": finish_reason}],
                        "usage": usage,
                        "amaterasu_stats": {
                            "prefill_ms": round((t_pf - t0) * 1000.0, 2),
                            "decode_tok_s": round(n_gen / max(1e-6, t1 - t_pf), 2),
                            "tau": round(spec_toks / max(1, spec_steps), 2) if spec_steps else 1.0,
                        },
                    })
    httpd = ThreadingHTTPServer((args.host, int(args.port)), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        eng.close()
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("ama")
    ap.add_argument("--ple", default=None)
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--draft-k", type=int, default=2)
    ap.add_argument("--verify-eps", type=float, default=0.0)
    ap.add_argument("--model-dir", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8044)
    ap.add_argument("--kv-bits", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=0)
    run_server(ap.parse_args())
