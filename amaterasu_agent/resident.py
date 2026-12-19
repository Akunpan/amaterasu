"""Personal Resident Daemon (Linger-style Auto-Park/Wake & Persistent SQLite Session Memory)."""

from __future__ import annotations

import heapq
import json
import sqlite3
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

class SessionStore:
    """Thread-safe SQLite WAL session memory with 16K-safe rolling compaction & audit log."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                sandbox_id TEXT NOT NULL DEFAULT 'sb_default',
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                turn_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts REAL NOT NULL,
                meta_json TEXT,
                consolidated INTEGER NOT NULL DEFAULT 0,
                archived INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_messages_sid_id ON messages (session_id, id);
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                event_type TEXT NOT NULL,
                session_id TEXT,
                detail_json TEXT
            );
            """
        )
        scols = {row[1] for row in self._conn.execute("PRAGMA table_info(sessions)").fetchall()}
        if "sandbox_id" not in scols:
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN sandbox_id TEXT NOT NULL DEFAULT 'sb_default'"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_sb_upd ON sessions (sandbox_id, updated_at DESC)"
        )
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()}
        if "consolidated" not in cols:
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN consolidated INTEGER NOT NULL DEFAULT 0"
            )
        if "archived" not in cols:
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
            )
        self._conn.commit()

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        meta: dict[str, Any] | None = None,
        sandbox_id: str | None = None,
    ) -> None:
        now = time.time()
        sb = str(sandbox_id or "sb_default")
        title_clean = " ".join((user_text or "New Session").strip().splitlines())[:60] or "New Session"
        meta_s = json.dumps(meta, ensure_ascii=False) if meta else None
        with self._lock:
            row = self._conn.execute(
                "SELECT turn_count, sandbox_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO sessions (session_id, sandbox_id, title, summary, created_at, updated_at, turn_count) "
                    "VALUES (?, ?, ?, '', ?, ?, 1)",
                    (session_id, sb, title_clean, now, now),
                )
            else:
                if row[1] != sb and sandbox_id is not None:
                    raise PermissionError(f"Session '{session_id}' belongs to another sandbox")
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ?, turn_count = turn_count + 1 WHERE session_id = ?",
                    (now, session_id),
                )
            self._conn.executemany(
                "INSERT INTO messages (session_id, role, content, ts, meta_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (session_id, "user", user_text, now, None),
                    (session_id, "assistant", assistant_text, now, meta_s),
                ],
            )
            self._conn.commit()

    @staticmethod
    def _compact_snippet(role: str, content: str) -> str:
        clean = " ".join(content.strip().split())
        if len(clean) > 120:
            clean = clean[:117] + "..."
        return f"- {role}: {clean}"

    def build_messages(
        self,
        session_id: str,
        incoming_messages: list[dict[str, Any]],
        max_context_chars: int = 64000,
        sandbox_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sys_parts: list[str] = []
        last_user = ""
        for m in incoming_messages or []:
            if not isinstance(m, dict):
                continue
            r = str(m.get("role") or "")
            c = str(m.get("content") or "")
            if r == "system" and c.strip():
                sys_parts.append(c.strip())
            elif r == "user":
                last_user = c

        summary_cap = min(3500, max(240, max_context_chars // 3))

        with self._lock:
            srow = self._conn.execute(
                "SELECT summary, sandbox_id FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if srow is not None and sandbox_id is not None and srow[1] != sandbox_id:
                srow = None
                rows = []
            else:
                rows = self._conn.execute(
                    "SELECT id, role, content FROM messages WHERE session_id = ? AND COALESCE(archived, 0) = 0 ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            summary = str(srow[0]) if srow else ""

            hist_chars = sum(len(c) for _, _, c in rows)
            budget = max(256, max_context_chars - len(last_user) - sum(len(s) for s in sys_parts))
            compacted_any = False

            while len(rows) > 2 and (hist_chars + len(summary)) > budget:
                split = max(2, len(rows) // 2)
                if len(rows) - split < 2:
                    split = len(rows) - 2
                if split <= 0:
                    break
                older = rows[:split]
                rows = rows[split:]
                snippets = [self._compact_snippet(r, c) for _, r, c in older]
                joined = (summary + "\n" if summary else "") + "\n".join(snippets)
                if len(joined) > summary_cap:
                    joined = joined[-summary_cap:]
                    nl = joined.find("\n")
                    if 0 <= nl < len(joined) - 20:
                        joined = joined[nl + 1 :]
                summary = joined
                max_id = older[-1][0]
                self._conn.execute(
                    "UPDATE messages SET archived = 1 WHERE session_id = ? AND id <= ?",
                    (session_id, max_id),
                )
                hist_chars = sum(len(c) for _, _, c in rows)
                compacted_any = True

            if compacted_any and srow is not None:
                self._conn.execute(
                    "UPDATE sessions SET summary = ?, updated_at = ? WHERE session_id = ?",
                    (summary, time.time(), session_id),
                )
                self._conn.commit()

            kept: list[tuple[str, str]] = []
            acc = len(summary)
            for _, r, c in reversed(rows):
                if kept and (acc + len(c)) > budget:
                    break
                kept.append((r, c))
                acc += len(c)
            kept.reverse()

        out: list[dict[str, Any]] = []
        if sys_parts:
            out.append({"role": "system", "content": "\n\n".join(sys_parts)})
        if summary:
            out.append({"role": "system", "content": f"[Session Summary]\n{summary}"})
        for r, c in kept:
            out.append({"role": r, "content": c})
        if last_user:
            out.append({"role": "user", "content": last_user})
        elif incoming_messages:
            last_m = incoming_messages[-1]
            if isinstance(last_m, dict):
                out.append({"role": str(last_m.get("role") or "user"), "content": str(last_m.get("content") or "")})
        return out

    def list_sessions(self, limit: int = 50, sandbox_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if sandbox_id is not None:
                rows = self._conn.execute(
                    "SELECT session_id, sandbox_id, title, summary, created_at, updated_at, turn_count "
                    "FROM sessions WHERE sandbox_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (str(sandbox_id), int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT session_id, sandbox_id, title, summary, created_at, updated_at, turn_count "
                    "FROM sessions ORDER BY updated_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {
                "session_id": sid,
                "sandbox_id": sb,
                "title": title,
                "summary": summary,
                "created_at": ca,
                "updated_at": ua,
                "turn_count": tc,
            }
            for sid, sb, title, summary, ca, ua, tc in rows
        ]

    def get_session(
        self, session_id: str, limit: int = 50, sandbox_id: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock:
            if sandbox_id is not None:
                srow = self._conn.execute(
                    "SELECT session_id, sandbox_id, title, summary, created_at, updated_at, turn_count "
                    "FROM sessions WHERE session_id = ? AND sandbox_id = ?",
                    (session_id, str(sandbox_id)),
                ).fetchone()
            else:
                srow = self._conn.execute(
                    "SELECT session_id, sandbox_id, title, summary, created_at, updated_at, turn_count "
                    "FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            if srow is None:
                return None
            mrows = self._conn.execute(
                "SELECT role, content, ts, meta_json FROM messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        msgs = []
        for role, content, ts, mjson in reversed(mrows):
            meta = None
            if mjson:
                try:
                    meta = json.loads(mjson)
                except Exception:
                    meta = None
            msgs.append({"role": role, "content": content, "ts": ts, "meta": meta})
        return {
            "session_id": srow[0],
            "sandbox_id": srow[1],
            "title": srow[2],
            "summary": srow[3],
            "created_at": srow[4],
            "updated_at": srow[5],
            "turn_count": srow[6],
            "messages": msgs,
        }

    def delete_session(self, session_id: str, sandbox_id: str | None = None) -> bool:
        with self._lock:
            if sandbox_id is not None:
                cur = self._conn.execute(
                    "DELETE FROM sessions WHERE session_id = ? AND sandbox_id = ?",
                    (session_id, str(sandbox_id)),
                )
                if cur.rowcount > 0:
                    self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            else:
                cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _pair_session_rows(rows: list[tuple[int, str, str, float, int]]) -> list[dict[str, Any]]:
        turns: list[dict[str, Any]] = []
        pending_u: tuple[int, str, float, int] | None = None
        tid = 0
        for mid, role, content, ts, cons in rows:
            if role == "user":
                if pending_u is not None:
                    tid += 1
                    turns.append({
                        "turn_id": tid,
                        "user": pending_u[1],
                        "assistant": "",
                        "ts": pending_u[2],
                        "message_ids": [pending_u[0]],
                        "needs_consolidation": pending_u[3] == 0,
                    })
                pending_u = (int(mid), content, float(ts), int(cons))
            elif role == "assistant":
                tid += 1
                if pending_u is not None:
                    turns.append({
                        "turn_id": tid,
                        "user": pending_u[1],
                        "assistant": content,
                        "ts": float(ts),
                        "message_ids": [pending_u[0], int(mid)],
                        "needs_consolidation": (pending_u[3] == 0 or int(cons) == 0),
                    })
                    pending_u = None
                else:
                    turns.append({
                        "turn_id": tid,
                        "user": "",
                        "assistant": content,
                        "ts": float(ts),
                        "message_ids": [int(mid)],
                        "needs_consolidation": int(cons) == 0,
                    })
        if pending_u is not None:
            tid += 1
            turns.append({
                "turn_id": tid,
                "user": pending_u[1],
                "assistant": "",
                "ts": pending_u[2],
                "message_ids": [pending_u[0]],
                "needs_consolidation": pending_u[3] == 0,
            })
        return turns

    def get_turn(self, session_id: str, turn_id: int) -> dict[str, Any] | None:
        if turn_id < 1:
            return None
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, ts, consolidated FROM messages "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        turns = self._pair_session_rows(rows)
        if turn_id > len(turns):
            return None
        t = turns[turn_id - 1]
        return {
            "session_id": session_id,
            "turn_id": t["turn_id"],
            "pointer": f"{session_id}#{t['turn_id']}",
            "user": t["user"],
            "assistant": t["assistant"],
            "ts": t["ts"],
        }

    def unconsolidated_turns(self, limit: int = 20, sandbox_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if sandbox_id is not None:
                sids = [
                    r[0]
                    for r in self._conn.execute(
                        "SELECT DISTINCT m.session_id FROM messages m "
                        "JOIN sessions s ON m.session_id = s.session_id "
                        "WHERE m.consolidated = 0 AND s.sandbox_id = ? ORDER BY m.id ASC",
                        (str(sandbox_id),),
                    ).fetchall()
                ]
            else:
                sids = [
                    r[0]
                    for r in self._conn.execute(
                        "SELECT DISTINCT session_id FROM messages WHERE consolidated = 0 ORDER BY id ASC"
                    ).fetchall()
                ]
            out: list[dict[str, Any]] = []
            for sid in sids:
                rows = self._conn.execute(
                    "SELECT id, role, content, ts, consolidated FROM messages "
                    "WHERE session_id = ? ORDER BY id ASC",
                    (sid,),
                ).fetchall()
                for t in self._pair_session_rows(rows):
                    if t["needs_consolidation"]:
                        out.append({
                            "session_id": sid,
                            "turn_id": t["turn_id"],
                            "user": t["user"],
                            "assistant": t["assistant"],
                            "message_ids": t["message_ids"],
                        })
                        if len(out) >= limit:
                            return out
        return out

    def mark_consolidated(self, message_ids: list[int]) -> None:
        if not message_ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE messages SET consolidated = 1 WHERE id = ?",
                [(int(mid),) for mid in message_ids],
            )
            self._conn.commit()

    def log_audit(
        self,
        event_type: str,
        detail: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> None:
        djson = json.dumps(detail, ensure_ascii=False) if detail else None
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_log (ts, event_type, session_id, detail_json) VALUES (?, ?, ?, ?)",
                (time.time(), str(event_type), session_id, djson),
            )
            self._conn.commit()

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, event_type, session_id, detail_json FROM audit_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for eid, ts, etype, sid, djson in rows:
            det = None
            if djson:
                try:
                    det = json.loads(djson)
                except Exception:
                    det = None
            events.append({"id": eid, "ts": ts, "event_type": etype, "session_id": sid, "detail": det})
        return events

    def counts(self, sandbox_id: str | None = None) -> dict[str, int]:
        with self._lock:
            if sandbox_id is not None:
                sc = self._conn.execute("SELECT COUNT(*) FROM sessions WHERE sandbox_id = ?", (str(sandbox_id),)).fetchone()[0]
                mc = self._conn.execute(
                    "SELECT COUNT(*) FROM messages m JOIN sessions s ON m.session_id = s.session_id WHERE s.sandbox_id = ?",
                    (str(sandbox_id),),
                ).fetchone()[0]
            else:
                sc = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                mc = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            ac = self._conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        return {"session_count": int(sc), "message_count": int(mc), "audit_count": int(ac)}

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

class ResidentManager:
    """Manages idle auto-park (VRAM -> 0 GB), transparent auto-wake, and daemon health."""

    def __init__(
        self,
        core_url: str,
        session_store: SessionStore | None = None,
        idle_park_sec: float = 0.0,
        poll_interval_sec: float = 5.0,
        memory_kg: Any = None,
        sleep_consolidate: bool = True,
        rem_distill_cb: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.core_url = str(core_url).rstrip("/")
        self.session_store = session_store
        self.memory_kg = memory_kg
        self.sleep_consolidate = bool(sleep_consolidate)
        self.rem_distill_cb = rem_distill_cb
        self.idle_park_sec = max(0.0, float(idle_park_sec))
        self.poll_interval_sec = max(0.02, float(poll_interval_sec))

        self._lock = threading.Lock()
        self._pwr_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._started_at = time.time()
        self._last_activity = time.monotonic()
        self._parked = False
        self._idle_parking = False
        self._in_flight = 0
        self._park_count = 0
        self._wake_count = 0
        self._last_wake_ms = 0.0
        self._prewarm_count = 0

    def start(self) -> None:
        if self.idle_park_sec <= 0.0 or self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._watchdog_loop, name="amaterasu-resident-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _post_core(self, path: str, timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.core_url}{path}",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}

    def _watchdog_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_interval_sec):
            with self._lock:
                should_try = (
                    not self._parked
                    and self._in_flight == 0
                    and (time.monotonic() - self._last_activity) >= self.idle_park_sec
                )
            if should_try:
                self._try_idle_park()

    def _try_idle_park(self) -> None:
        with self._pwr_lock:
            with self._lock:
                if (
                    self._parked
                    or self._in_flight > 0
                    or (time.monotonic() - self._last_activity) < self.idle_park_sec
                ):
                    return
                self._idle_parking = True
            try:
                self._park_locked(reason="idle_timeout")
            finally:
                with self._lock:
                    self._idle_parking = False

    def consolidate_now(self, use_llm: bool = False) -> dict[str, Any]:
        if self.memory_kg is None or self.session_store is None:
            return {"turns_processed": 0, "facts_upserted": 0, "episodes_added": 0, "used_llm": False}
        turns = self.session_store.unconsolidated_turns(limit=24)
        if not turns:
            return {"turns_processed": 0, "facts_upserted": 0, "episodes_added": 0, "used_llm": False}
        res = self.memory_kg.consolidate_turns(
            turns, core_url=(self.core_url if use_llm else None)
        )
        mids: list[int] = []
        for t in turns:
            mids.extend(t.get("message_ids") or [])
        self.session_store.mark_consolidated(mids)
        self.session_store.log_audit("sleep_consolidate", res)
        return res

    def rem_distill_now(self) -> dict[str, Any]:
        if self.rem_distill_cb is None:
            return {"ok": False, "skipped": True, "reason": "no_callback"}
        try:
            res = self.rem_distill_cb() or {}
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        if self.session_store is not None:
            self.session_store.log_audit("rem_distill", res)
        return res

    def _park_locked(self, reason: str) -> dict[str, Any]:
        if self.sleep_consolidate and self.memory_kg is not None and self.session_store is not None:
            try:
                self.consolidate_now(use_llm=(reason == "idle_timeout"))
            except Exception:
                pass
        try:
            res = self._post_core("/v1/system/park", timeout=15.0)
            with self._lock:
                self._parked = True
                self._park_count += 1
            if self.session_store is not None:
                self.session_store.log_audit("park", {"reason": reason, "response": res})
            rem_res = None
            if reason == "idle_timeout" and self.rem_distill_cb is not None:
                rem_res = self.rem_distill_now()
            out = {"ok": True, "status": res.get("status", "parked"), "reason": reason}
            if rem_res is not None:
                out["rem_distill"] = rem_res
            return out
        except Exception as exc:
            return {"ok": False, "error": str(exc), "reason": reason}

    def park_now(self, reason: str = "manual") -> dict[str, Any]:
        with self._pwr_lock:
            return self._park_locked(reason=reason)

    def _wake_locked(self, reason: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = self._post_core("/v1/system/wake", timeout=30.0)
            wake_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                self._parked = False
                self._wake_count += 1
                self._last_wake_ms = wake_ms
                self._last_activity = time.monotonic()
            if self.session_store is not None:
                self.session_store.log_audit(
                    "wake", {"reason": reason, "wake_ms": wake_ms, "response": res}
                )
            return {
                "ok": True,
                "woke": True,
                "status": res.get("status", "awake"),
                "wake_ms": wake_ms,
                "reason": reason,
                "response": res,
            }
        except Exception as exc:
            return {"ok": False, "woke": False, "error": str(exc), "reason": reason}

    def wake_now(self, reason: str = "manual") -> dict[str, Any]:
        with self._pwr_lock:
            return self._wake_locked(reason=reason)

    @contextmanager
    def gpu_request(self) -> Iterator[dict[str, Any]]:
        woke_info = {"woke": False, "auto_woke": False, "wake_ms": 0.0}
        with self._lock:
            self._in_flight += 1
            need_wake = self._parked or self._idle_parking
        if need_wake:
            with self._pwr_lock:
                with self._lock:
                    still_parked = self._parked
                if still_parked:
                    wres = self._wake_locked(reason="auto_wake")
                    woke_info["woke"] = bool(wres.get("ok"))
                    woke_info["auto_woke"] = bool(wres.get("ok"))
                    woke_info["wake_ms"] = float(wres.get("wake_ms", 0.0))
        try:
            yield woke_info
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
                self._last_activity = time.monotonic()

    def trigger_prewarm(
        self,
        prompts: list[str],
        max_tokens: int = 144,
        repetition_penalty: float = 1.08,
        sandbox_id: str = "sb_default",
    ) -> bool:
        """Fire-and-forget speculative batch=4 prewarm into Core's agent_ring when idle."""
        cleaned = [str(p) for p in (prompts or []) if str(p).strip()][:4]
        if not cleaned:
            return False
        with self._lock:
            if self._parked or self._idle_parking or self._in_flight > 0:
                return False
            self._prewarm_count += 1

        payload = json.dumps(
            {
                "prompts": cleaned,
                "max_tokens": int(max_tokens),
                "repetition_penalty": float(repetition_penalty),
                "sandbox_id": str(sandbox_id or "sb_default"),
            },
            ensure_ascii=False,
        ).encode("utf-8")

        def _send() -> None:
            try:
                req = urllib.request.Request(
                    f"{self.core_url}/v1/chat/prewarm",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    resp.read()
            except Exception:
                pass

        threading.Thread(
            target=_send, name="amaterasu-bg-prewarm-trigger", daemon=True
        ).start()
        return True

    def core_status(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.core_url}/v1/models", timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            st = data.get("amaterasu_status")
            if isinstance(st, dict) and "parked" in st:
                with self._lock:
                    if not self._idle_parking:
                        self._parked = bool(st["parked"])
            return {"reachable": True, "amaterasu_status": st}
        except Exception as exc:
            return {"reachable": False, "error": str(exc)}

    def status(self) -> dict[str, Any]:
        core = self.core_status()
        with self._lock:
            now_mono = time.monotonic()
            snap = {
                "parked": self._parked,
                "idle_park_sec": self.idle_park_sec,
                "idle_sec": round(max(0.0, now_mono - self._last_activity), 2),
                "in_flight": self._in_flight,
                "park_count": self._park_count,
                "wake_count": self._wake_count,
                "last_wake_ms": self._last_wake_ms,
                "prewarm_count": self._prewarm_count,
                "uptime_sec": round(max(0.0, time.time() - self._started_at), 2),
                "core": core,
            }
        if self.session_store is not None:
            snap["sessions"] = self.session_store.counts()
        return snap

class GpuScheduler:
    """4-tier priority scheduler (P0 Control > P1 Chat > P2 Harness > P3 Idle) for a single GPU."""

    P0_CONTROL = 0
    P1_CHAT = 1
    P2_HARNESS = 2
    P3_IDLE = 3

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._active_prio: int | None = None
        self._seq = 0
        self._waiters: list[tuple[int, int]] = []
        self._waiting_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}

    @contextmanager
    def acquire(
        self, priority: int, abort_prewarm_cb: Callable[[], None] | None = None
    ) -> Iterator[None]:
        prio = int(priority)
        if prio <= self.P1_CHAT and abort_prewarm_cb is not None:
            try:
                abort_prewarm_cb()
            except Exception:
                pass
        with self._cond:
            if not self._busy and not self._waiters:
                self._busy = True
                self._active_prio = prio
            else:
                self._seq += 1
                ticket = (prio, self._seq)
                heapq.heappush(self._waiters, ticket)
                self._waiting_counts[prio] = self._waiting_counts.get(prio, 0) + 1
                removed = False
                try:
                    while True:
                        if not self._busy and self._waiters and self._waiters[0][1] == ticket[1]:
                            heapq.heappop(self._waiters)
                            removed = True
                            self._busy = True
                            self._active_prio = prio
                            break
                        self._cond.wait(timeout=0.05)
                finally:
                    if not removed and ticket in self._waiters:
                        self._waiters.remove(ticket)
                        heapq.heapify(self._waiters)
                    self._waiting_counts[prio] = max(0, self._waiting_counts.get(prio, 0) - 1)
        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._active_prio = None
                self._cond.notify_all()

    @contextmanager
    def try_acquire_idle(self) -> Iterator[bool]:
        """Non-blocking acquire for P3 Idle work; yields False immediately if higher work is active/waiting."""
        acquired = False
        with self._cond:
            if not self._busy and not any(self._waiting_counts.get(p, 0) > 0 for p in (0, 1, 2)):
                self._busy = True
                self._active_prio = self.P3_IDLE
                acquired = True
        try:
            yield acquired
        finally:
            if acquired:
                with self._cond:
                    self._busy = False
                    self._active_prio = None
                    self._cond.notify_all()

    def has_waiting_high(self) -> bool:
        with self._cond:
            return (self._waiting_counts.get(0, 0) + self._waiting_counts.get(1, 0)) > 0

    def queue_depth(self) -> dict[str, int]:
        with self._cond:
            return {
                "p1": self._waiting_counts.get(1, 0),
                "p2": self._waiting_counts.get(2, 0),
                "p3": self._waiting_counts.get(3, 0),
            }
