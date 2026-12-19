# -*- coding: utf-8 -*-
"""AMATERASU Append-Only Event Store: Single source of truth for sessions, branching/forking, and rewind."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any


class SessionEventStore:
    """Append-only JSONL event log per (sandbox_id, session_id) with derived message projection, fork, and rewind."""

    def __init__(self, sandbox_mgr: Any) -> None:
        self.sandbox_mgr = sandbox_mgr
        self._lock = threading.Lock()
        self._seq_cache: dict[tuple[str, str], int] = {}

    def _current_seq_locked(self, sb_id: str, session_id: str, lp: Path) -> int:
        key = (sb_id, self._safe_id(session_id))
        if key in self._seq_cache:
            return self._seq_cache[key]
        seq = 0
        if lp.exists():
            for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    seq += 1
        self._seq_cache[key] = seq
        return seq

    def _events_dir(self, sb_id: str) -> Path:
        d = self.sandbox_mgr.tasks_dir(sb_id).parent / "harness_events"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _safe_id(self, session_id: str) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]", "_", str(session_id or "default"))[:80]

    def log_path(self, sb_id: str, session_id: str) -> Path:
        return self._events_dir(sb_id) / f"{self._safe_id(session_id)}.jsonl"

    def read_events(self, sb_id: str, session_id: str) -> list[dict[str, Any]]:
        lp = self.log_path(sb_id, session_id)
        if not lp.exists():
            return []
        out: list[dict[str, Any]] = []
        with self._lock:
            for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                with suppress(Exception):
                    out.append(json.loads(ln))
        return out

    def append(self, sb_id: str, session_id: str, ev_type: str, **payload: Any) -> dict[str, Any]:
        lp = self.log_path(sb_id, session_id)
        key = (sb_id, self._safe_id(session_id))
        with self._lock:
            seq = self._current_seq_locked(sb_id, session_id, lp) + 1
            rec = {"seq": seq, "ts": round(time.time(), 3), "type": ev_type, **payload}
            with lp.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._seq_cache[key] = seq
            return rec

    def append_messages(self, sb_id: str, session_id: str, messages: list[dict[str, str]], replace_all: bool = False) -> int:
        """Append new message events (or record a snapshot reset when replace_all=True)."""
        lp = self.log_path(sb_id, session_id)
        key = (sb_id, self._safe_id(session_id))
        with self._lock:
            seq = self._current_seq_locked(sb_id, session_id, lp)
            records: list[dict[str, Any]] = []
            if replace_all:
                seq += 1
                records.append({"seq": seq, "ts": round(time.time(), 3), "type": "snapshot", "messages": [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]})
            else:
                for m in messages:
                    seq += 1
                    records.append({"seq": seq, "ts": round(time.time(), 3), "type": "msg", "role": str(m.get("role", "user")), "content": str(m.get("content", ""))})
            with lp.open("a", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self._seq_cache[key] = seq
            return seq

    def project_messages(self, sb_id: str, session_id: str, up_to_seq: int | None = None) -> list[dict[str, str]]:
        """Derive current LLM messages purely from the append-only event stream (honoring rewind & snapshot)."""
        events = self.read_events(sb_id, session_id)
        if up_to_seq is not None:
            events = [e for e in events if int(e.get("seq", 0)) <= int(up_to_seq)]

        # Resolve effective timeline (rewind events logically truncate earlier events without mutating the log)
        active: list[dict[str, Any]] = []
        for ev in events:
            et = ev.get("type")
            if et == "rewind":
                target = int(ev.get("to_seq", 0))
                active = [a for a in active if int(a.get("seq", 0)) <= target]
            else:
                active.append(ev)

        msgs: list[dict[str, str]] = []
        for ev in active:
            et = ev.get("type")
            if et == "snapshot":
                raw_m = ev.get("messages")
                if isinstance(raw_m, list):
                    msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in raw_m]
            elif et == "msg":
                msgs.append({"role": str(ev.get("role", "user")), "content": str(ev.get("content", ""))})
        return msgs

    def fork_session(
        self,
        sb_id: str,
        source_session_id: str,
        new_session_id: str | None = None,
        up_to_seq: int | None = None,
    ) -> dict[str, Any]:
        """Branch a new session from any point in source_session_id's append-only log."""
        src_events = self.read_events(sb_id, source_session_id)
        if not src_events:
            return {"ok": False, "error": f"Source session '{source_session_id}' has no events"}
        max_seq = int(src_events[-1].get("seq", len(src_events)))
        cut = max_seq if up_to_seq is None else max(1, min(max_seq, int(up_to_seq)))
        msgs = self.project_messages(sb_id, source_session_id, up_to_seq=cut)
        branch_id = str(new_session_id or f"{self._safe_id(source_session_id)}_fork_{uuid.uuid4().hex[:5]}")
        lp = self.log_path(sb_id, branch_id)
        with self._lock:
            now = round(time.time(), 3)
            recs = [
                {"seq": 1, "ts": now, "type": "fork_from", "parent": source_session_id, "parent_seq": cut},
                {"seq": 2, "ts": now, "type": "snapshot", "messages": msgs},
            ]
            tmp = lp.with_suffix(".jsonl.tmp")
            tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
            os.replace(tmp, lp)
        return {
            "ok": True,
            "sandbox_id": sb_id,
            "parent_session_id": source_session_id,
            "parent_seq": cut,
            "session_id": branch_id,
            "messages": len(msgs),
        }

    def rewind_session(self, sb_id: str, session_id: str, to_seq: int) -> dict[str, Any]:
        """Non-destructively rewind a session to an earlier event seq by appending a rewind event."""
        events = self.read_events(sb_id, session_id)
        if not events:
            return {"ok": False, "error": f"Session '{session_id}' has no events"}
        target = max(1, int(to_seq))
        rec = self.append(sb_id, session_id, "rewind", to_seq=target)
        msgs = self.project_messages(sb_id, session_id)
        return {"ok": True, "sandbox_id": sb_id, "session_id": session_id, "rewound_to_seq": target, "event_seq": rec["seq"], "messages": len(msgs)}

    def clear_session(self, sb_id: str, session_id: str) -> None:
        with self._lock:
            self._seq_cache.pop((sb_id, self._safe_id(session_id)), None)
            with suppress(Exception):
                self.log_path(sb_id, session_id).unlink(missing_ok=True)

    def list_sessions(self, sb_id: str) -> list[dict[str, Any]]:
        ed = self._events_dir(sb_id)
        out: list[dict[str, Any]] = []
        for lp in sorted(ed.glob("*.jsonl")):
            sid = lp.stem
            evs = self.read_events(sb_id, sid)
            parent = next((e.get("parent") for e in evs if e.get("type") == "fork_from"), None)
            msgs = self.project_messages(sb_id, sid)
            out.append({
                "session_id": sid,
                "events": len(evs),
                "messages": len(msgs),
                "parent": parent,
                "updated_at": evs[-1].get("ts") if evs else lp.stat().st_mtime,
            })
        out.sort(key=lambda x: float(x.get("updated_at") or 0.0), reverse=True)
        return out
