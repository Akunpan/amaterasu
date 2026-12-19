"""3-Tier Memory Coordinator (L1 VRAM Context / L2 RAM Hot Index / L3 SSD FTS5 & .amastate)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from .memory_kg import TemporalMemoryKG, _norm, _tokenize

class MemoryTierCoordinator:
    """Manages physically isolated per-sandbox KG + FTS5 archives + RAM hot caches + L3 .amastate files."""

    def __init__(self, sandbox_mgr: Any) -> None:
        self.sandbox_mgr = sandbox_mgr
        self._lock = threading.Lock()
        self._kgs: dict[str, TemporalMemoryKG] = {}
        self._l2_cache: dict[str, dict[str, Any]] = {}

    def _get_kg(self, sb_id: str) -> TemporalMemoryKG:
        with self._lock:
            if sb_id not in self._kgs:
                dbp = self.sandbox_mgr.memory_db_path(sb_id)
                kg = TemporalMemoryKG(dbp)
                self._ensure_tier_schema(kg)
                self._kgs[sb_id] = kg
            return self._kgs[sb_id]

    @staticmethod
    def _ensure_tier_schema(kg: TemporalMemoryKG) -> None:
        with kg._lock:
            cols = {r[1] for r in kg._conn.execute("PRAGMA table_info(facts)").fetchall()}
            if "pinned" not in cols:
                kg._conn.execute("ALTER TABLE facts ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            kg._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS archive_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_archive_sid ON archive_turns (session_id, id DESC);
                """
            )
            try:
                kg._conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS archive_turns_fts "
                    "USING fts5(session_id UNINDEXED, content, tokenize='trigram')"
                )
            except sqlite3.OperationalError:
                try:
                    kg._conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS archive_turns_fts "
                        "USING fts5(session_id UNINDEXED, content, tokenize='unicode61')"
                    )
                except sqlite3.OperationalError:
                    pass
            kg._conn.commit()

    def _invalidate_l2(self, sb_id: str) -> None:
        with self._lock:
            self._l2_cache.pop(sb_id, None)

    def _get_l2_hot(self, sb_id: str, kg: TemporalMemoryKG) -> dict[str, Any]:
        with self._lock:
            cached = self._l2_cache.get(sb_id)
            if cached is not None:
                return cached
        with kg._lock:
            fact_rows = kg._conn.execute(
                "SELECT f.id, s.name, f.relation, f.object_text, f.confidence, f.importance, "
                "f.access_count, f.pinned, f.last_accessed "
                "FROM facts f JOIN entities s ON f.subject_id = s.id "
                "WHERE f.valid_until IS NULL "
                "ORDER BY f.pinned DESC, f.access_count DESC, f.last_accessed DESC LIMIT 1000"
            ).fetchall()
            ent_count = kg._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        hot_facts = []
        for fid, sname, rel, obj, conf, imp, acc, pin, la in fact_rows:
            summary = f"{sname} {rel} {obj}"
            hot_facts.append({
                "id": int(fid),
                "summary": summary,
                "toks": set(_tokenize(summary)),
                "norm": _norm(summary),
                "confidence": float(conf),
                "importance": float(imp),
                "access_count": int(acc),
                "pinned": bool(pin),
                "last_accessed": float(la),
            })
        entry = {
            "entities": int(ent_count),
            "facts": hot_facts,
            "promoted": [],  # L3 archive snippets promoted into RAM
            "built_at": time.time(),
        }
        with self._lock:
            self._l2_cache[sb_id] = entry
        return entry

    def _query_l3_archive(self, kg: TemporalMemoryKG, query: str, limit: int = 4) -> list[dict[str, Any]]:
        q_clean = " ".join(str(query or "").strip().split())
        toks = [t for t in _tokenize(query) if len(t) >= 2][:6]
        if not toks and len(q_clean) >= 2:
            toks = [q_clean]
        if not toks:
            return []
        hits: list[dict[str, Any]] = []
        fts_toks = [t.replace('"', "") for t in toks if len(t) >= 3]
        if not fts_toks and len(q_clean) >= 3:
            fts_toks = [q_clean.replace('"', "")]
        with kg._lock:
            rows = []
            if fts_toks:
                try:
                    fts_q = " OR ".join(f'"{t}"' for t in fts_toks[:6] if t)
                    if fts_q:
                        rows = kg._conn.execute(
                            "SELECT rowid, session_id, snippet(archive_turns_fts, 1, '', '', '...', 24) "
                            "FROM archive_turns_fts WHERE archive_turns_fts MATCH ? LIMIT ?",
                            (fts_q, int(limit)),
                        ).fetchall()
                except sqlite3.Error:
                    rows = []
            if not rows:
                like_toks = toks[:3]
                clauses = " OR ".join("(user_text LIKE ? OR assistant_text LIKE ?)" for _ in like_toks)
                params: list[Any] = []
                for t in like_toks:
                    lp = f"%{t}%"
                    params.extend((lp, lp))
                params.append(int(limit))
                rows = kg._conn.execute(
                    f"SELECT id, session_id, user_text || ' -> ' || assistant_text "
                    f"FROM archive_turns WHERE {clauses} "
                    f"ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()
        for rid, sid, snip in rows:
            clean = " ".join(str(snip or "").split())[:220]
            if clean:
                hits.append({
                    "id": f"arc_{rid}",
                    "tier": "L3",
                    "summary": f"[{sid}] {clean}",
                    "score": 0.72,
                    "pinned": False,
                })
        return hits

    def recall(self, sb_id: str, query: str, top_k: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        kg = self._get_kg(sb_id)
        hot = self._get_l2_hot(sb_id, kg)
        q_norm = _norm(query)
        q_toks = set(_tokenize(q_norm))
        if not q_norm:
            hits = [
                {
                    "id": f["id"],
                    "tier": "L2",
                    "summary": f["summary"],
                    "score": 1.0 if f["pinned"] else 0.8,
                    "pinned": f["pinned"],
                }
                for f in hot["facts"][:top_k]
            ]
            return {"hits": hits, "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2), "context_text": ""}
        scored: list[tuple[float, dict[str, Any]]] = []

        for f in hot["facts"]:
            if not q_toks and not f["pinned"]:
                continue
            ov = len(f["toks"] & q_toks)
            sub_hit = bool(q_norm and (f["norm"] in q_norm or any(t in f["norm"] for t in q_toks)))
            if ov == 0 and not sub_hit and not f["pinned"]:
                continue
            base = (ov / max(1, len(q_toks))) if q_toks else 0.0
            if sub_hit:
                base += 0.35
            if f["pinned"]:
                base += 0.65
            sc = round(min(0.99, base * 0.7 + 0.1 * min(3.0, f["importance"])), 3)
            if sc >= 0.2 or f["pinned"]:
                scored.append((sc, {
                    "id": f["id"],
                    "tier": "L2",
                    "summary": f["summary"],
                    "score": sc,
                    "pinned": f["pinned"],
                }))

        for pr in hot.get("promoted") or []:
            pr_norm = _norm(pr["summary"])
            pr_toks = set(_tokenize(pr_norm))
            ov = len(pr_toks & q_toks)
            sub_hit = bool(q_norm and (q_norm in pr_norm or any(t in pr_norm for t in q_toks)))
            if ov > 0 or sub_hit:
                sc = round(min(0.92, 0.55 + 0.15 * max(ov, 1 if sub_hit else 0)), 3)
                scored.append((sc, {"id": pr["id"], "tier": "L2", "summary": pr["summary"], "score": sc, "pinned": False}))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [h for _, h in scored[:top_k]]
        seen_sum = {h["summary"] for h in hits}

        if len(hits) < top_k and q_toks:
            l3_hits = self._query_l3_archive(kg, query, limit=max(2, top_k - len(hits)))
            for lh in l3_hits:
                if lh["summary"] in seen_sum:
                    continue
                hits.append(lh)
                seen_sum.add(lh["summary"])
                with self._lock:
                    prom = hot.setdefault("promoted", [])
                    if not any(p["id"] == lh["id"] for p in prom):
                        prom.append({"id": lh["id"], "summary": lh["summary"]})
                        if len(prom) > 64:
                            del prom[: len(prom) - 64]

        recall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if hits:
            lines = [f"- [{h['tier']}] {h['summary']}" for h in hits[:top_k]]
            ctx_text = "[Recalled Memory]\n" + "\n".join(lines)
        else:
            ctx_text = ""
        return {"hits": hits[:top_k], "recall_ms": recall_ms, "context_text": ctx_text}

    def archive_turn(
        self,
        sb_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        turn_id: int = 1,
    ) -> dict[str, Any]:
        kg = self._get_kg(sb_id)
        now = time.time()
        with kg._lock:
            cur = kg._conn.execute(
                "INSERT INTO archive_turns (session_id, user_text, assistant_text, ts) VALUES (?, ?, ?, ?)",
                (str(session_id), str(user_text), str(assistant_text), now),
            )
            rid = int(cur.lastrowid)
            try:
                kg._conn.execute(
                    "INSERT INTO archive_turns_fts (rowid, session_id, content) VALUES (?, ?, ?)",
                    (rid, str(session_id), f"{user_text}\n{assistant_text}"),
                )
            except sqlite3.OperationalError:
                pass
            kg._conn.commit()
        res = kg.consolidate_turns([
            {"session_id": session_id, "turn_id": turn_id, "user": user_text, "assistant": assistant_text}
        ])
        self._invalidate_l2(sb_id)
        return {"archived_id": rid, **res}

    def pin_fact(
        self,
        sb_id: str,
        fact_id: int | None = None,
        text: str | None = None,
        pinned: bool = True,
    ) -> dict[str, Any]:
        kg = self._get_kg(sb_id)
        if fact_id is None and text:
            res = kg.upsert_fact("note", "pinned", str(text).strip()[:240], importance=2.0)
            fact_id = int(res["fact_id"])
        if fact_id is None:
            raise ValueError("fact_id or text required")
        with kg._lock:
            cur = kg._conn.execute(
                "UPDATE facts SET pinned = ?, importance = MAX(importance, 2.0) WHERE id = ?",
                (1 if pinned else 0, int(fact_id)),
            )
            kg._conn.commit()
            updated = cur.rowcount > 0
        self._invalidate_l2(sb_id)
        return {"ok": updated, "fact_id": int(fact_id), "pinned": bool(pinned)}

    def delete_fact(self, sb_id: str, fact_id: int) -> bool:
        kg = self._get_kg(sb_id)
        with kg._lock:
            cur = kg._conn.execute("DELETE FROM facts WHERE id = ?", (int(fact_id),))
            kg._conn.commit()
            deleted = cur.rowcount > 0
        self._invalidate_l2(sb_id)
        return deleted

    def consolidate(
        self,
        sb_id: str,
        session_store: Any,
        core_url: str | None = None,
        use_llm: bool = False,
    ) -> dict[str, Any]:
        kg = self._get_kg(sb_id)
        turns = session_store.unconsolidated_turns(limit=24, sandbox_id=sb_id)
        if not turns:
            return {"turns_processed": 0, "facts_upserted": 0, "episodes_added": 0, "used_llm": False}
        res = kg.consolidate_turns(turns, core_url=(core_url if use_llm else None))
        mids: list[int] = []
        for t in turns:
            mids.extend(t.get("message_ids") or [])
        session_store.mark_consolidated(mids)
        self._invalidate_l2(sb_id)
        return res

    def stats(
        self,
        sb_id: str,
        core_status: dict[str, Any] | None = None,
        active_session: str | None = None,
        l1_tokens: int = 0,
    ) -> dict[str, Any]:
        kg = self._get_kg(sb_id)
        hot = self._get_l2_hot(sb_id, kg)
        with kg._lock:
            total_f = kg._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            arc_c = kg._conn.execute("SELECT COUNT(*) FROM archive_turns").fetchone()[0]
        sdir = self.sandbox_mgr.states_dir(sb_id)
        st_files = list(sdir.glob("*.amastate"))
        st_mb = round(sum(p.stat().st_size for p in st_files) / (1024.0 * 1024.0), 2)
        cs = core_status or {}
        return {
            "sandbox_id": sb_id,
            "l1_context": {
                "active_session": active_session,
                "tokens": int(l1_tokens),
                "budget_max": 8192,
            },
            "l2_ram": {
                "state_slots_used": int(cs.get("pslots_used", 0)),
                "state_slots_max": int(cs.get("pslots_cap", 24)),
                "ram_gb": round(float(cs.get("pslots_mb", 0.0)) / 1024.0, 3),
                "kg_hot_entities": int(hot["entities"]),
                "kg_hot_facts": len(hot["facts"]),
            },
            "l3_ssd": {
                "state_files": len(st_files),
                "state_disk_mb": st_mb,
                "kg_archive_facts": int(total_f),
                "fts_indexed_turns": int(arc_c),
            },
        }

    def state_file_path(self, sb_id: str, session_id: str) -> Path:
        safe_sid = re.sub(r"[^a-zA-Z0-9._-]", "_", str(session_id or "default"))[:80]
        return self.sandbox_mgr.states_dir(sb_id) / f"{safe_sid}.amastate"

    def save_state_via_core(
        self, core_url: str, sb_id: str, session_id: str, model_id: str
    ) -> dict[str, Any]:
        pth = self.state_file_path(sb_id, session_id)
        pth.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"path": str(pth), "model_id": str(model_id)}, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{core_url.rstrip('/')}/v1/state/save",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as r:
                res = json.loads(r.read().decode("utf-8", errors="replace"))
            res["path"] = str(pth)
            return res
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def try_load_state_via_core(
        self, core_url: str, sb_id: str, session_id: str, model_id: str
    ) -> dict[str, Any]:
        pth = self.state_file_path(sb_id, session_id)
        if not pth.exists():
            return {"ok": False, "missing": True}
        payload = json.dumps({"path": str(pth), "model_id": str(model_id)}, ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{core_url.rstrip('/')}/v1/state/load",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as r:
                return json.loads(r.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close(self) -> None:
        with self._lock:
            for kg in self._kgs.values():
                kg.close()
            self._kgs.clear()
            self._l2_cache.clear()
