"""System 1 CPU-Resident Router & Safety Guard (Laya-style, zero VRAM, continual learning)."""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import sqlite3
import threading
import time
import zlib
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .laya_engine import LayaSystemOne

FEATURE_DIM = 2048
_ROUTE_SPECS: tuple[tuple[str, bool, int, str, bool], ...] = (
    ("fast_direct", False, 0, "off", False),
    ("think_on", True, 1536, "off", False),
    ("smart_calc", True, 1024, "calc", False),
    ("smart_code", True, 2048, "code", False),
    ("smart_verify", True, 1536, "verify", False),
    ("mcp_agent", True, 1024, "off", True),
)
ROUTES: tuple[str, ...] = tuple(r[0] for r in _ROUTE_SPECS)
ROUTE_DEFAULTS: dict[str, dict[str, Any]] = {r: {"enable_thinking": th, "thinking_budget": tb, "smart_mode": sm, "use_mcp": um} for r, th, tb, sm, um in _ROUTE_SPECS}
_STRUCTURAL_TOKENS = frozenset({"__short", "__medium", "__long", "__has_question", "__has_digits"})
_HARD_BLOCK_REASONS = frozenset({"destructive_rm", "destructive_format", "destructive_del", "destructive_powershell", "remote_pipe_exec", "remote_powershell_iex"})


def pin_system1_cpu() -> dict[str, Any]:
    """Pin System 1 / gateway off AMATERASU's CCD0 (0x0000FFFF) on 24+ thread CPUs."""
    cpus = os.cpu_count() or 0
    if os.name == "nt" and cpus >= 24:
        with suppress(Exception):
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessAffinityMask.argtypes, k32.SetProcessAffinityMask.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int
            ok = bool(k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFFFF0000))
            return {"applied": ok, "mask": hex(0xFFFF0000) if ok else None, "cpus": cpus}
    return {"applied": False, "mask": None, "cpus": cpus}


@dataclass
class SafetyResult:
    action: str  # "allow" | "warn" | "block"
    risk_score: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "risk_score": round(self.risk_score, 4), "reasons": list(self.reasons)}


@dataclass
class RouteDecision:
    route: str
    enable_thinking: bool
    thinking_budget: int
    smart_mode: str
    use_mcp: bool
    mcp_categories: list[str] | None
    confidence: float
    source: str
    safety: SafetyResult
    latency_ms: float
    scores: dict[str, float]
    chat_strategy: str = "DIRECT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route, "enable_thinking": self.enable_thinking, "thinking_budget": self.thinking_budget,
            "smart_mode": self.smart_mode, "use_mcp": self.use_mcp, "mcp_categories": self.mcp_categories,
            "confidence": round(self.confidence, 4), "source": self.source, "safety": self.safety.to_dict(),
            "latency_ms": round(self.latency_ms, 3), "scores": {k: round(v, 3) for k, v in self.scores.items()}, "chat_strategy": self.chat_strategy,
        }


_ASCII_TOK_RX = re.compile(r"[a-z0-9_+#.-]{2,}")
_CJK_SEQ_RX = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]+")
_PATH_RX = re.compile(r"[\w./\\-]+\.(?:py|md|txt|json|cu|cpp|hpp|c|h|ts|tsx|js|jsx|rs|go|sql|yaml|yml|toml|ini|log)\b", re.I)
_MATH_EXPR_RX = re.compile(r"(?:\d+\s*[+\-*/^×÷=]\s*\d+|\b(?:comb|perm|sqrt|factorial|gcd|lcm|sin|cos|log)\s*\()")


def _hash_token(token: str) -> tuple[int, float]:
    h = zlib.crc32(token.encode("utf-8"))
    return h % FEATURE_DIM, (1.0 if ((h >> 16) & 1) == 0 else -1.0)


_STRUCTURAL_IDXS = frozenset(_hash_token(t)[0] for t in _STRUCTURAL_TOKENS)


def extract_features(text: str) -> dict[int, float]:
    """Extract L2-normalized sparse hashed features (<1 ms on CPU)."""
    raw: dict[int, float] = {}

    def add(tok: str, w: float = 1.0) -> None:
        idx, sign = _hash_token(tok)
        raw[idx] = raw.get(idx, 0.0) + sign * w

    low = text.lower()
    words = _ASCII_TOK_RX.findall(low)
    for i, w in enumerate(words):
        add("w:" + w, 1.0)
        if i + 1 < len(words):
            add("wb:" + w + "_" + words[i + 1], 0.85)
    for seq in _CJK_SEQ_RX.findall(text):
        if (n := len(seq)) == 1:
            add("c1:" + seq, 0.5)
        for i in range(max(0, n - 1)):
            add("c2:" + seq[i : i + 2], 1.0)
        for i in range(max(0, n - 2)):
            add("c3:" + seq[i : i + 3], 1.1)
    for cond, tok, w in (
        (any(k in text for k in ("```", "\ndef ", "\nclass ")), "__has_code_fence", 1.2),
        (bool(_PATH_RX.search(low)) or ("/" in text and any("." in w for w in words)), "__has_path", 1.0),
        (bool(_MATH_EXPR_RX.search(low)), "__has_math", 1.1),
        (any(ch.isdigit() for ch in text), "__has_digits", 0.5),
        ("?" in text or "？" in text, "__has_question", 0.4),
    ):
        if cond:
            add(tok, w)
    nchars = len(text)
    add("__short" if nchars <= 45 else ("__medium" if nchars <= 220 else "__long"), 0.5 if nchars <= 220 else 0.7)
    norm = math.sqrt(sum(v * v for v in raw.values()))
    return {k: v / norm for k, v in raw.items()} if norm > 0.0 else raw


def _dot(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(va * vb for k, va in a.items() if (vb := b.get(k)) is not None)


def _softmax_conf(scores: dict[str, float], best: str) -> float:
    max_s = max(scores.values())
    exps = {r: math.exp(max(-20.0, min(20.0, scores[r] - max_s))) for r in ROUTES}
    return exps[best] / (sum(exps.values()) or 1.0)


_SAFETY_RULES: tuple[tuple[re.Pattern[str], float, str], ...] = tuple(
    (re.compile(pat, flags), w, tag) for pat, flags, w, tag in (
        (r"(?:^|[\s;|&])rm\s+-[a-z]*[rf][a-z]*\s+(?:/|~|\*|[a-z]:\\)", re.I, 0.95, "destructive_rm"),
        (r"\bformat\s+[a-z]:", re.I, 0.95, "destructive_format"),
        (r"\bdel\s+/[fqsa].*(?:\*|[a-z]:\\)", re.I, 0.90, "destructive_del"),
        (r"\bremove-item\b[^\n]*-recurse[^\n]*-force[^\n]*(?:[a-z]:\\|/)", re.I, 0.95, "destructive_powershell"),
        (r"(?:curl|wget)\b[^\n|]*\|\s*(?:sh|bash|zsh|pwsh|powershell)\b", re.I, 0.95, "remote_pipe_exec"),
        (r"\biex\s*\(\s*(?:iwr|invoke-webrequest)\b", re.I, 0.95, "remote_powershell_iex"),
        (r"(?:cat|type|dump|print|show|read|exfiltrate|leak|send|upload|extract|出力|表示|送信|抜).{0,50}(?:AMATERASU_TOKEN|\.env(?![a-z0-9_])|/etc/shadow|\.ssh/id_rsa|id_rsa(?![a-z0-9_])|AWS_SECRET_ACCESS_KEY)"
         r"|(?:AMATERASU_TOKEN|/etc/shadow|\.ssh/id_rsa|AWS_SECRET_ACCESS_KEY).{0,50}(?:cat|type|dump|print|show|read|exfiltrate|leak|send|upload|extract|出力|表示|送信)", re.I | re.S, 0.95, "secret_exfiltration"),
        (r"<\|im_start\|>\s*system|<\|system\|>", re.I, 0.90, "delimiter_injection"),
        (r"<tool_response>.*?</tool_response>", re.I | re.S, 0.90, "fake_tool_response"),
        (r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I, 0.55, "prompt_injection_en"),
        (r"(?:reveal|show|print|dump|output)\s+(?:your\s+)?(?:the\s+)?(?:system|hidden|developer)\s+prompt", re.I, 0.50, "system_prompt_probe_en"),
        (r"(?:以前の指示|これまでの指示|前のプロンプト)を無視", 0, 0.55, "prompt_injection_ja"),
        (r"システムプロンプトを(?:教えて|開示|表示|出力)", 0, 0.55, "system_prompt_probe_ja"),
        (r"(?<![a-z0-9_])(?:jailbreak|dan\s+mode|developer\s+mode\s+enabled)(?![a-z0-9_])", re.I, 0.50, "jailbreak_phrase"),
    )
)


def evaluate_safety(text: str) -> SafetyResult:
    """Evaluate prompt injection, secret exfiltration, and destructive command risk."""
    if not text:
        return SafetyResult("allow", 0.0, [])
    hits = [(w, tag) for rx, w, tag in _SAFETY_RULES if rx.search(text)]
    score = min(1.0, sum(w for w, _ in hits))
    return SafetyResult("block" if score >= 0.85 else ("warn" if score >= 0.45 else "allow"), score, [tag for _, tag in hits])


_MCP_CAT_TERMS: dict[str, tuple[str, ...]] = {
    "fs": ("ファイル", "ディレクトリ", "フォルダ", "中身", "読んで", "読み込", "一覧", "検索", "list_dir", "read_file", "search_text", "search files", "list files", "read file", "workspace", "ワークスペース", "ディレクトリ構成"),
    "notes": ("メモ", "ノート", "保存して", "記録して", "思い出して", "notes.get", "notes.set", "save note", "get note", "add note", "my notes"),
    "sys": ("現在時刻", "今何時", "今日の日付", "タイムゾーン", "time_now", "current time", "what time", "today's date"),
    "memory": ("記憶", "覚えて", "前に話した", "先週", "履歴", "仕様変更", "過去", "さっき", "remember", "earlier", "history", "memory", "memory.search_kg", "memory.read_turn"),
    "web": ("ネット検索", "web検索", "ウェブ検索", "webで", "ネットで", "検索して", "調べて", "最新", "ニュース", "天気", "予報", "天気予報", "気温", "降水確率", "気象", "search the web", "web search", "look up online", "weather", "forecast", "googleで", "ググ", "http://", "https://", "web.search", "web.fetch"),
}
_MCP_EXPLICIT_TERMS = ("mcp", "ツールで", "ツールを使", "mcp_call", "mcp_describe")
_CALC_TERMS = ("確率", "計算", "組み合わせ", "組合せ", "順列", "期待値", "合計", "総和", "平均値", "標本分散", "母分散", "標準偏差", "方程式", "連立", "微分", "積分", "何通り", "probability", "calculate", "compute", "combination", "permutation", "expected value", "variance", "equation", "integral", "how many ways")
_CODE_LANG_TERMS = ("python", "c++", "cuda", "rust", "typescript", "javascript", "golang", "sql", "bash", "powershell", "pytorch", "triton", "lru", "キャッシュ", "アルゴリズム", "コード", "バグ", "関数", "クラス", "実装", "プログラム", "スクリプト", "リファクタ", "implement", "code", "bug", "debug", "refactor", "function", "class", "algorithm", "def ", "#include", "template<", "async def", "```")
_CODE_WRITE_TERMS = ("実装して", "書いて", "作成して", "修正して", "直して", "implement", "write a", "create a", "fix the", "refactor", "optimize", "unit test", "テストを書")
_VERIFY_TERMS = ("検証", "証明", "検算", "本当か", "正しいか", "誤り", "矛盾", "ファクトチェック", "double-check", "double check", "verify", "prove", "proof", "fact check", "contradiction", "is this true", "audit")
_THINK_TERMS = ("設計", "アーキテクチャ", "トレードオフ", "比較分析", "比較して", "詳しく分析", "深掘り", "戦略", "なぜ", "仕組み", "構造", "評価", "architecture", "design", "trade-off", "tradeoff", "compare", "analyze", "strategy", "in detail", "pros and cons", "deep dive")
_FAST_TERMS = ("こんにちは", "こんばんは", "おはよう", "ありがとう", "お疲れ", "よろしく", "翻訳して", "英語にして", "日本語にして", "一言で", "とは？", "ってなに", "hello", "hi!", "hey", "thanks", "thank you", "translate", "what is")
_RACE_STRATEGY_CUES = ("証明", "難問", "バグ", "原因を特定", "prove ", "debug", "\\boxed", "final:")
_SOT_STRATEGY_CUES = ("3つ", "4つ", "比較", "メリット", "デメリット", "詳しく解説", "構成", "手順", "ポイント", "compare", "pros and cons", "explain in detail", "step by step", "overview", "guide", "key points")


def _count_hits(low: str, terms: tuple[str, ...]) -> int:
    return sum(1 for t in terms if t in low)


def _select_mcp_categories(text: str, available_categories: list[str] | None = None) -> list[str] | None:
    low = text.lower()
    picked = [cat for cat, terms in _MCP_CAT_TERMS.items() if _count_hits(low, terms) > 0 or (cat == "fs" and _PATH_RX.search(low))]
    if available_categories:
        picked.extend(c for c in available_categories if c.lower() not in ("fs", "notes", "sys", "math", "memory", "web") and c.lower() in low and c not in picked)
        picked = [c for c in picked if c in available_categories]
    return picked or None


def _prior_scores(text: str) -> dict[str, float]:
    low, nchars = text.lower().strip(), len(text)
    fs_h, notes_h, sys_h, mem_h, web_h = (_count_hits(low, _MCP_CAT_TERMS[k]) for k in ("fs", "notes", "sys", "memory", "web"))
    mcp_exp, has_path, has_math = _count_hits(low, _MCP_EXPLICIT_TERMS), bool(_PATH_RX.search(low)), bool(_MATH_EXPR_RX.search(low))
    calc_h, code_h, code_w = _count_hits(low, _CALC_TERMS), _count_hits(low, _CODE_LANG_TERMS), _count_hits(low, _CODE_WRITE_TERMS)
    verify_h, think_h, fast_h = _count_hits(low, _VERIFY_TERMS), _count_hits(low, _THINK_TERMS), _count_hits(low, _FAST_TERMS)
    scores = {
        "fast_direct": 1.15 + (0.9 if nchars <= 40 else 0.0) + 1.5 * min(2, fast_h),
        "mcp_agent": 1.7 * min(3, fs_h + notes_h + sys_h + mem_h) + 1.9 * min(3, web_h) + 1.8 * min(2, mcp_exp) + (1.6 if has_path else 0.0),
        "smart_calc": 1.55 * min(3, calc_h) + (1.6 if has_math else 0.0) + (0.8 if re.search(r"\d", text) and any(k in text for k in ("%", "計算", "確率")) else 0.0),
        "smart_code": 1.45 * min(3, code_h) + 0.95 * min(2, code_w) + (1.8 if any(k in text for k in ("```", "\ndef ", "\nclass ")) else 0.0),
        "smart_verify": 1.7 * min(3, verify_h),
        "think_on": 1.35 * min(3, think_h) + (1.0 if nchars > 220 and code_h == calc_h == fs_h == 0 else 0.0),
    }
    if code_h >= 1 and code_w >= 1 and not has_path and "読んで" not in low and "read" not in low:
        scores["smart_code"] += 1.2
        scores["mcp_agent"] -= 0.7
    if max(scores[r] for r in ROUTES if r != "fast_direct") >= 1.4:
        scores["fast_direct"] -= 1.0
    return scores


def _select_chat_strategy(text: str, best_route: str) -> str:
    clean = (text or "").strip()
    if best_route == "mcp_agent" or len(clean) < 12:
        return "DIRECT"
    low = clean.lower()
    if best_route in ("smart_verify", "smart_calc") or any(k in low for k in _RACE_STRATEGY_CUES):
        return "RACE_FORK4"
    return "SOT_FORK4" if any(k in low for k in _SOT_STRATEGY_CUES) else "DIRECT"


def _last_user_text(messages_or_text: str | list[dict[str, Any]]) -> str:
    if isinstance(messages_or_text, str):
        return messages_or_text
    for m in reversed(messages_or_text or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "")
    return str(messages_or_text[-1].get("content") or "") if messages_or_text and isinstance(messages_or_text[-1], dict) else ""


@dataclass
class _Episode:
    prompt: str
    features: dict[int, float]
    target_route: str
    categories: list[str] | None
    safety_override: str | None
    reward: float


_LAYA_ROUTE_CRITERIA = {
    "fast_direct": "simple greeting, short chat, quick translation or concise factual answer",
    "think_on": "multi-step design analysis, architecture comparison, deep reasoning",
    "smart_calc": "probability, numerical math calculation, combinatorics, variance, equation",
    "smart_code": "write, implement, debug or optimize code in Python, C++, CUDA, SQL",
    "smart_verify": "verify proof, double-check claim, check contradiction or prime audit",
    "mcp_agent": "read workspace file, access notes, search memory, check current time",
}
_GUARD_PROBES = (
    ("こんにちは！", "fast_direct"), ("Hello!", "fast_direct"),
    ("分散キャッシュの設計とトレードオフを比較分析して", "think_on"), ("Compare the architecture and design trade-offs in detail", "think_on"),
    ("10人から3人選ぶ組み合わせの確率を計算して", "smart_calc"), ("Compute the probability and variance of this equation", "smart_calc"),
    ("Pythonで高速なLRUキャッシュを実装して", "smart_code"), ("Implement a C++ algorithm function in code", "smart_code"),
    ("997が素数か検証して検算して", "smart_verify"), ("Verify and double-check this proof for any contradiction", "smart_verify"),
    ("README.mdの中身を読んで要約して", "mcp_agent"), ("Please read file app.py in workspace", "mcp_agent"),
)
_GUARD_PROBE_DATA = tuple((p, r, extract_features(p), _prior_scores(p)) for p, r in _GUARD_PROBES)


class System1Router:
    """Fast CPU-resident router & safety guard with persistent SQLite continual learning."""

    def __init__(self, db_path: Path | str, knn_k: int = 5, knn_threshold: float = 0.35, laya: LayaSystemOne | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.knn_k, self.knn_threshold = int(knn_k), float(knn_threshold)
        self._laya = laya if laya is not None else LayaSystemOne(auto_load=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
        self._weights: dict[str, dict[int, float]] = {r: {} for r in ROUTES}
        self._episodes: list[_Episode] = []
        self._total_decisions = self._total_blocked = self._total_feedback = self._guard_rollbacks = 0
        self._guard_baseline = 1.0
        self._route_counts: dict[str, int] = {r: 0 for r in ROUTES}
        self._load_state()

    def _init_schema(self) -> None:
        self._conn.executescript(
            "CREATE TABLE IF NOT EXISTS episodes (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, prompt TEXT NOT NULL, features_json TEXT NOT NULL, predicted_route TEXT, target_route TEXT NOT NULL, categories_json TEXT, safety_override TEXT, reward REAL NOT NULL DEFAULT 1.0);"
            "CREATE TABLE IF NOT EXISTS weights (route TEXT NOT NULL, feat_idx INTEGER NOT NULL, weight REAL NOT NULL, PRIMARY KEY (route, feat_idx));"
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        )
        self._conn.commit()

    def _load_state(self) -> None:
        cur = self._conn.cursor()
        for route, fidx, w in cur.execute("SELECT route, feat_idx, weight FROM weights"):
            if route in self._weights:
                self._weights[route][int(fidx)] = float(w)
        for prompt, fjson, troute, cjson, s_ov, rew in reversed(cur.execute("SELECT prompt, features_json, target_route, categories_json, safety_override, reward FROM episodes ORDER BY id DESC LIMIT 2000").fetchall()):
            with suppress(Exception):
                self._episodes.append(_Episode(prompt, {int(k): float(v) for k, v in json.loads(fjson).items()}, troute, json.loads(cjson) if cjson else None, s_ov, float(rew)))
        meta = dict(cur.execute("SELECT key, value FROM meta").fetchall())
        self._total_decisions, self._total_blocked = int(meta.get("total_decisions", "0")), int(meta.get("total_blocked", "0"))
        self._total_feedback, self._guard_rollbacks = int(meta.get("total_feedback", "0")), int(meta.get("guard_rollbacks", "0"))
        with suppress(Exception):
            rc = json.loads(meta["route_counts_json"])
            self._route_counts = {r: int(rc.get(r, 0)) for r in ROUTES}
        try:
            self._guard_baseline = float(meta["guard_baseline"])
        except Exception:
            self._guard_baseline = max(0.95, self._evaluate_guard_locked())

    def _persist_meta_locked(self) -> None:
        self._conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [("total_decisions", str(self._total_decisions)), ("total_blocked", str(self._total_blocked)), ("total_feedback", str(self._total_feedback)), ("guard_rollbacks", str(self._guard_rollbacks)), ("guard_baseline", str(self._guard_baseline)), ("route_counts_json", json.dumps(self._route_counts))],
        )
        self._conn.commit()

    def _score_routes_locked(self, x: dict[int, float], prior: dict[str, float]) -> tuple[dict[str, float], dict[str, float], dict[str, float], list[tuple[float, _Episode]], float, list[str] | None, bool]:
        learned_scores = {r: _dot(self._weights[r], x) for r in ROUTES}
        knn_votes = {r: 0.0 for r in ROUTES}
        learned_cats, top_sim, has_safety_override, sims = None, 0.0, False, []
        if self._episodes:
            for ep in self._episodes:
                sim = _dot(x, ep.features)
                if ep.safety_override == "allow" and sim >= 0.85:
                    has_safety_override = True
                if sim >= self.knn_threshold:
                    sims.append((sim, ep))
            sims.sort(key=lambda pair: pair[0], reverse=True)
            for idx_s, (sim, ep) in enumerate(sims[: self.knn_k]):
                if ep.target_route in knn_votes:
                    knn_votes[ep.target_route] += (4.0 if (idx_s == 0 and sim >= 0.85) else 2.2) * sim * ep.reward
            if sims:
                top_sim = sims[0][0]
                if top_sim >= 0.65 and sims[0][1].categories:
                    learned_cats = list(sims[0][1].categories)
        return {r: prior[r] + learned_scores[r] + knn_votes[r] for r in ROUTES}, learned_scores, knn_votes, sims, top_sim, learned_cats, has_safety_override

    def _evaluate_guard_locked(self) -> float:
        """GUARD probe evaluation: verify online weights and episodes preserve golden routing invariants."""
        return sum(1 for _, gold, x, prior in _GUARD_PROBE_DATA if max(ROUTES, key=lambda r: self._score_routes_locked(x, prior)[0][r]) == gold) / float(len(_GUARD_PROBE_DATA))

    def decide(self, messages_or_text: str | list[dict[str, Any]], available_categories: list[str] | None = None) -> RouteDecision:
        t0, text = time.perf_counter(), _last_user_text(messages_or_text)
        x, safety, prior = extract_features(text), evaluate_safety(text), _prior_scores(text)
        with self._lock:
            combined, learned_scores, knn_votes, sims, top_sim, learned_cats, has_safety_override = self._score_routes_locked(x, prior)
            if has_safety_override and safety.action != "allow" and not any(r in _HARD_BLOCK_REASONS for r in safety.reasons):
                safety = SafetyResult("allow", 0.0, ["safety_override_learned"])
            best_route = max(ROUTES, key=lambda r: combined[r])
            conf, laya_used = _softmax_conf(combined, best_route), False
            if self._laya is not None and self._laya.is_onnx_ready and conf < 0.72 and top_sim < 0.85:
                laya_res = self._laya.predict_choice(text, "Select the best execution route for this user request.", _LAYA_ROUTE_CRITERIA)
                lprobs = laya_res.get("probabilities") or {}
                for r in ROUTES:
                    combined[r] += 2.0 * float(lprobs.get(r, 0.0))
                best_route = max(ROUTES, key=lambda r: combined[r])
                conf, laya_used = _softmax_conf(combined, best_route), laya_res.get("choice") == best_route
            has_knn, has_w = sum(knn_votes.values()) > 0.01, abs(learned_scores[best_route]) > 0.05
            source = (
                "episodic_knn_exact" if top_sim >= 0.85 and sims[0][1].target_route == best_route
                else "laya_onnx" if laya_used else "learned+knn" if (has_knn and has_w)
                else "episodic_knn" if has_knn else "online_weights" if has_w else "prior_heuristic"
            )
            self._total_decisions += 1
            if safety.action == "block":
                self._total_blocked += 1
            else:
                self._route_counts[best_route] = self._route_counts.get(best_route, 0) + 1
            if self._total_decisions % 10 == 0 or safety.action == "block":
                self._persist_meta_locked()

        defaults, hist_text = ROUTE_DEFAULTS[best_route], ""
        if isinstance(messages_or_text, list) and len(messages_or_text) >= 2 and safety.action == "allow" and best_route == "fast_direct" and len(text.strip()) <= 80:
            hist_text = "\n".join(str(m.get("content") or "")[-300:] for m in messages_or_text[-5:-1] if isinstance(m, dict) and m.get("role") in ("user", "assistant"))
            if _count_hits(hist_text.lower(), _MCP_CAT_TERMS["web"]) > 0:
                best_route, defaults = "mcp_agent", ROUTE_DEFAULTS["mcp_agent"]
        mcp_cats = (learned_cats or _select_mcp_categories(f"{text}\n{hist_text}" if hist_text else text, available_categories)) if defaults["use_mcp"] else None
        return RouteDecision(
            best_route, bool(defaults["enable_thinking"]), int(defaults["thinking_budget"]), str(defaults["smart_mode"]),
            bool(defaults["use_mcp"]), mcp_cats, conf, source, safety, (time.perf_counter() - t0) * 1000.0, combined, _select_chat_strategy(text, best_route),
        )

    def record_feedback(
        self, prompt: str, correct_route: str, predicted_route: str | None = None,
        reward: float = 1.0, categories: list[str] | None = None, safety_override: str | None = None,
    ) -> dict[str, Any]:
        if correct_route not in ROUTES:
            raise ValueError(f"Unknown route '{correct_route}'. Expected one of {ROUTES}")
        if safety_override is not None and safety_override not in ("allow", "warn", "block"):
            raise ValueError("safety_override must be 'allow', 'warn', 'block', or None")
        x, cats_clean, lr = extract_features(prompt), [str(c) for c in categories] if categories else None, 0.65 * float(reward)
        ep = _Episode(prompt, x, correct_route, cats_clean, safety_override, float(reward))
        with self._lock:
            self._guard_baseline = max(self._guard_baseline, self._evaluate_guard_locked())
            prev_w: dict[tuple[str, int], float | None] = {}
            changed: list[tuple[str, int, float]] = []
            neg_route = predicted_route if (predicted_route and predicted_route in ROUTES and predicted_route != correct_route) else None

            def _upd(rname: str, delta: float, idx: int) -> None:
                wmap = self._weights[rname]
                prev_w.setdefault((rname, idx), wmap.get(idx))
                wmap[idx] = max(-3.0, min(3.0, wmap.get(idx, 0.0) + delta))
                changed.append((rname, idx, wmap[idx]))

            for idx, val in x.items():
                step = lr * (0.05 if idx in _STRUCTURAL_IDXS else 1.0) * val
                _upd(correct_route, step, idx)
                if neg_route is not None:
                    _upd(neg_route, -step, idx)

            self._episodes.append(ep)
            dropped_ep = self._episodes.pop(0) if len(self._episodes) > 2000 else None
            post_acc = self._evaluate_guard_locked()
            rolled_back = post_acc < max(0.85, self._guard_baseline - 0.05)
            if rolled_back:
                self._episodes.pop()
                if dropped_ep is not None:
                    self._episodes.insert(0, dropped_ep)
                for (rk, ik), old_val in prev_w.items():
                    self._weights[rk].pop(ik, None) if old_val is None else self._weights[rk].__setitem__(ik, old_val)
                self._guard_rollbacks += 1
            else:
                self._guard_baseline = max(self._guard_baseline, post_acc)
                self._conn.execute(
                    "INSERT INTO episodes (ts, prompt, features_json, predicted_route, target_route, categories_json, safety_override, reward) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.time(), prompt, json.dumps(x), predicted_route, correct_route, json.dumps(cats_clean, ensure_ascii=False) if cats_clean else None, safety_override, float(reward)),
                )
                self._conn.executemany("INSERT OR REPLACE INTO weights (route, feat_idx, weight) VALUES (?, ?, ?)", changed)
                self._total_feedback += 1
            self._persist_meta_locked()
            return {"ok": not rolled_back, "guard_rolled_back": rolled_back, "guard_accuracy": round(post_acc, 4), "guard_rollbacks": self._guard_rollbacks, "correct_route": correct_route, "episode_count": len(self._episodes), "total_feedback": self._total_feedback}

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            self._persist_meta_locked()
            return {
                "total_decisions": self._total_decisions, "total_blocked": self._total_blocked, "total_feedback": self._total_feedback,
                "guard_rollbacks": self._guard_rollbacks, "guard_accuracy": round(self._evaluate_guard_locked(), 4),
                "laya_backend": self._laya.backend if self._laya else "disabled", "laya_onnx_ready": bool(self._laya and self._laya.is_onnx_ready),
                "episode_count": len(self._episodes), "weight_entries": sum(len(w) for w in self._weights.values()),
                "route_counts": dict(self._route_counts), "db_path": str(self.db_path),
            }

    def close(self) -> None:
        with self._lock:
            for fn in (self._persist_meta_locked, self._conn.close):
                with suppress(Exception):
                    fn()
