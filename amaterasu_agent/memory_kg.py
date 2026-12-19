"""Temporal Knowledge Graph + CCD1 Personalized PageRank + Sleep-Time Consolidation."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())

def _tokenize(text: str) -> list[str]:
    low = text.lower()
    ascii_toks = re.findall(r"[a-z0-9_.-]{2,}", low)
    cjk_seqs = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]{2,}", low)
    return ascii_toks + cjk_seqs

_REL_VERB_RX = re.compile(
    r"\b([A-Za-z0-9_.-]{2,48})\s+(depends_on|uses|requires|calls|implements|extends|targets|replaces|outputs)\s+([A-Za-z0-9_.-]{2,48})\b"
)
_ASSIGN_RX = re.compile(
    r"([A-Za-z0-9_.-]{2,32}(?:\s+[A-Za-z0-9_.-]{2,32})?)\s*(?:=|:=)\s*([^\n,;。]{1,80})"
)
_STOP_SUBJ_PREFIX_RX = re.compile(
    r"^(?:please|set|use|with|let|make|keep|the|a|an|that|this|and|for|to|of|in|on)\s+",
    re.I,
)
_COLON_RX = re.compile(
    r"(?:^|\n)\s*([A-Za-z0-9_.-]{2,32}|[\u4e00-\u9fff\u30a0-\u30ff]{2,20}):\s+([^\n。]{1,80})"
)
_JA_CFG_RX = re.compile(
    r"([A-Za-z0-9_.-]{2,32}|[\u4e00-\u9fff\u30a0-\u30ff]{2,20})を([^\n、。]{1,60})に(?:変更|設定|固定|更新|切替)"
)
_FILE_REF_RX = re.compile(
    r"[\w./\\-]+\.(?:py|md|txt|json|cu|cpp|h|ts|js|rs|ps1|bat|db)\b"
)

class TemporalMemoryKG:
    """Thread-safe SQLite WAL temporal KG with PPR association search and FadeMem decay."""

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
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                norm_name TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'concept',
                access_count INTEGER NOT NULL DEFAULT 1,
                last_accessed REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_entities_norm ON entities (norm_name);

            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                object_text TEXT NOT NULL,
                object_entity_id INTEGER,
                session_id TEXT,
                turn_id INTEGER,
                valid_from REAL NOT NULL,
                valid_until REAL,
                confidence REAL NOT NULL DEFAULT 1.0,
                importance REAL NOT NULL DEFAULT 1.0,
                access_count INTEGER NOT NULL DEFAULT 1,
                last_accessed REAL NOT NULL,
                source_snippet TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_facts_subj_rel ON facts (subject_id, relation, valid_until);
            CREATE INDEX IF NOT EXISTS idx_facts_active ON facts (valid_until);

            CREATE TABLE IF NOT EXISTS edges (
                src_id INTEGER NOT NULL,
                dst_id INTEGER NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (src_id, dst_id)
            );

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                turn_id INTEGER NOT NULL,
                pointer TEXT NOT NULL,
                gist TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 1,
                last_accessed REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_episodes_ptr ON episodes (session_id, turn_id);
            """
        )
        self._conn.commit()

    def _ensure_entity_locked(self, name: str, kind: str = "concept", now: float | None = None) -> int:
        ts = now or time.time()
        clean = str(name).strip()
        nrm = _norm(clean)
        row = self._conn.execute(
            "SELECT id FROM entities WHERE norm_name = ?", (nrm,)
        ).fetchone()
        if row is not None:
            eid = int(row[0])
            self._conn.execute(
                "UPDATE entities SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                (ts, eid),
            )
            return eid
        cur = self._conn.execute(
            "INSERT INTO entities (name, norm_name, kind, access_count, last_accessed) VALUES (?, ?, ?, 1, ?)",
            (clean, nrm, kind, ts),
        )
        return int(cur.lastrowid)

    def _add_edge_locked(self, a: int, b: int, delta: float = 1.0, now: float | None = None) -> None:
        if a == b:
            return
        ts = now or time.time()
        for src, dst in ((a, b), (b, a)):
            self._conn.execute(
                "INSERT INTO edges (src_id, dst_id, weight, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(src_id, dst_id) DO UPDATE SET weight = weight + excluded.weight, updated_at = excluded.updated_at",
                (src, dst, float(delta), ts),
            )

    def upsert_fact(
        self,
        subject: str,
        relation: str,
        object_text: str,
        session_id: str | None = None,
        turn_id: int | None = None,
        confidence: float = 1.0,
        importance: float = 1.0,
        source_snippet: str = "",
        co_entities: list[str] | None = None,
    ) -> dict[str, Any]:
        subj_clean = str(subject or "").strip()
        rel_clean = _norm(relation).replace(" ", "_")
        obj_clean = str(object_text or "").strip()
        if not subj_clean or not rel_clean or not obj_clean:
            raise ValueError("subject, relation, and object_text must be non-empty")

        now = time.time()
        norm_obj = _norm(obj_clean)
        with self._lock:
            subj_id = self._ensure_entity_locked(subj_clean, kind="entity", now=now)
            obj_eid: int | None = None
            if len(obj_clean) <= 80:
                obj_eid = self._ensure_entity_locked(obj_clean, kind="value", now=now)

            active = self._conn.execute(
                "SELECT id, object_text FROM facts WHERE subject_id = ? AND relation = ? AND valid_until IS NULL",
                (subj_id, rel_clean),
            ).fetchall()

            same_id: int | None = None
            to_invalidate: list[int] = []
            for fid, prev_obj in active:
                if _norm(prev_obj) == norm_obj:
                    same_id = int(fid)
                else:
                    to_invalidate.append(int(fid))

            if to_invalidate:
                self._conn.executemany(
                    "UPDATE facts SET valid_until = ? WHERE id = ?",
                    [(now, fid) for fid in to_invalidate],
                )

            if same_id is not None and not to_invalidate:
                self._conn.execute(
                    "UPDATE facts SET access_count = access_count + 1, last_accessed = ?, "
                    "confidence = MAX(confidence, ?), importance = MAX(importance, ?) WHERE id = ?",
                    (now, float(confidence), float(importance), same_id),
                )
                status = "reinforced"
                fact_id = same_id
            else:
                cur = self._conn.execute(
                    "INSERT INTO facts (subject_id, relation, object_text, object_entity_id, session_id, turn_id, "
                    "valid_from, valid_until, confidence, importance, access_count, last_accessed, source_snippet) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 1, ?, ?)",
                    (
                        subj_id,
                        rel_clean,
                        obj_clean,
                        obj_eid,
                        session_id,
                        turn_id,
                        now,
                        float(confidence),
                        float(importance),
                        now,
                        source_snippet[:240] if source_snippet else None,
                    ),
                )
                fact_id = int(cur.lastrowid)
                status = "updated" if to_invalidate else "inserted"

            if obj_eid is not None:
                self._add_edge_locked(subj_id, obj_eid, delta=1.0, now=now)
            if co_entities:
                co_ids = [subj_id]
                for ce in co_entities:
                    ces = str(ce or "").strip()
                    if ces and len(ces) <= 80:
                        co_ids.append(self._ensure_entity_locked(ces, now=now))
                for i in range(len(co_ids)):
                    for j in range(i + 1, len(co_ids)):
                        self._add_edge_locked(co_ids[i], co_ids[j], delta=0.5, now=now)

            self._conn.commit()

        return {
            "status": status,
            "fact_id": fact_id,
            "invalidated": len(to_invalidate),
        }

    def record_episode(
        self,
        session_id: str,
        turn_id: int,
        gist: str,
        entity_names: list[str] | None = None,
    ) -> int:
        now = time.time()
        ptr = f"{session_id}#{turn_id}"
        clean_ents = []
        seen: set[str] = set()
        for e in entity_names or []:
            es = str(e or "").strip()
            if es and len(es) <= 80 and _norm(es) not in seen:
                seen.add(_norm(es))
                clean_ents.append(es)
        with self._lock:
            eids = [self._ensure_entity_locked(e, now=now) for e in clean_ents[:12]]
            for i in range(len(eids)):
                for j in range(i + 1, len(eids)):
                    self._add_edge_locked(eids[i], eids[j], delta=0.5, now=now)
            cur = self._conn.execute(
                "INSERT INTO episodes (session_id, turn_id, pointer, gist, entities_json, created_at, access_count, last_accessed) "
                "VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                (session_id, int(turn_id), ptr, str(gist)[:300], json.dumps(clean_ents, ensure_ascii=False), now, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def query_ppr(self, query: str, top_k: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_low = _norm(query)
        q_toks = set(_tokenize(q_low))
        now = time.time()

        with self._lock:
            ent_rows = self._conn.execute(
                "SELECT id, name, norm_name FROM entities"
            ).fetchall()
            edge_rows = self._conn.execute(
                "SELECT src_id, dst_id, weight FROM edges"
            ).fetchall()
            fact_rows = self._conn.execute(
                "SELECT f.id, s.id, s.name, f.relation, f.object_text, f.object_entity_id, "
                "f.session_id, f.turn_id, f.valid_from, f.confidence, f.importance, f.access_count "
                "FROM facts f JOIN entities s ON f.subject_id = s.id "
                "WHERE f.valid_until IS NULL"
            ).fetchall()
            ep_rows = self._conn.execute(
                "SELECT id, session_id, turn_id, pointer, gist, entities_json, created_at, access_count "
                "FROM episodes ORDER BY id DESC LIMIT 500"
            ).fetchall()

        norm_to_id = {nrm: int(eid) for eid, _, nrm in ent_rows}
        id_to_name = {int(eid): name for eid, name, _ in ent_rows}

        seed_weights: dict[int, float] = {}
        for eid, _, nrm in ent_rows:
            ei = int(eid)
            if len(nrm) >= 2 and nrm in q_low:
                seed_weights[ei] = max(seed_weights.get(ei, 0.0), 1.0 + 0.1 * min(10, len(nrm)))
            else:
                etoks = set(_tokenize(nrm))
                ov = len(etoks & q_toks)
                if ov > 0:
                    seed_weights[ei] = max(seed_weights.get(ei, 0.0), float(ov) / max(1, len(etoks)))

        if not seed_weights and q_toks:
            for _, sid, sname, rel, obj_txt, obj_eid, *_ in fact_rows:
                ftoks = set(_tokenize(f"{sname} {rel.replace('_', ' ')} {obj_txt}"))
                ov = len(ftoks & q_toks)
                if ov > 0:
                    seed_weights[int(sid)] = seed_weights.get(int(sid), 0.0) + float(ov)
                    if obj_eid is not None:
                        seed_weights[int(obj_eid)] = seed_weights.get(int(obj_eid), 0.0) + 0.8 * ov

        ppr: dict[int, float] = {}
        if seed_weights:
            total_s = sum(seed_weights.values()) or 1.0
            seed_dist = {k: v / total_s for k, v in seed_weights.items()}

            adj: dict[int, list[tuple[int, float]]] = {}
            out_sum: dict[int, float] = {}
            for src, dst, w in edge_rows:
                s_i, d_i, wf = int(src), int(dst), max(0.0, float(w))
                if wf <= 0.0:
                    continue
                adj.setdefault(s_i, []).append((d_i, wf))
                out_sum[s_i] = out_sum.get(s_i, 0.0) + wf

            alpha = 0.25
            damping = 1.0 - alpha
            ppr = dict(seed_dist)
            for _ in range(12):
                nxt = {k: alpha * v for k, v in seed_dist.items()}
                for node, prob in ppr.items():
                    if prob <= 1e-9:
                        continue
                    neighbors = adj.get(node)
                    denom = out_sum.get(node, 0.0)
                    if not neighbors or denom <= 0.0:
                        for sk, sv in seed_dist.items():
                            nxt[sk] = nxt.get(sk, 0.0) + damping * prob * sv
                        continue
                    for nb, wf in neighbors:
                        nxt[nb] = nxt.get(nb, 0.0) + damping * prob * (wf / denom)
                ppr = nxt

        scored_facts: list[tuple[float, tuple[Any, ...]]] = []
        for row in fact_rows:
            fid, sid, sname, rel, obj_txt, obj_eid, sess_id, turn_id, vfrom, conf, imp, acc = row
            rel_human = rel.replace("_", " ")
            g_score = ppr.get(int(sid), 0.0) + (0.85 * ppr.get(int(obj_eid), 0.0) if obj_eid else 0.0)

            ftoks = set(_tokenize(f"{sname} {rel_human} {obj_txt}"))
            lex_ov = len(ftoks & q_toks) / max(1, len(q_toks)) if q_toks else 0.0
            relevance = g_score + 0.35 * lex_ov
            if relevance <= 1e-6:
                continue

            age_days = max(0.0, (now - float(vfrom)) / 86400.0)
            decay = math.exp(-age_days / (14.0 * (1.0 + math.log1p(int(acc))) * max(0.5, float(imp))))
            score = relevance * decay * float(imp) * float(conf)
            scored_facts.append((score, row))

        scored_facts.sort(key=lambda item: item[0], reverse=True)
        top_facts_raw = scored_facts[: max(1, int(top_k))]

        facts_out: list[dict[str, Any]] = []
        hit_fact_ids: list[int] = []
        for sc, row in top_facts_raw:
            fid, sid, sname, rel, obj_txt, obj_eid, sess_id, turn_id, vfrom, conf, imp, acc = row
            hit_fact_ids.append(int(fid))
            facts_out.append(
                {
                    "fact_id": int(fid),
                    "subject": sname,
                    "relation": rel,
                    "object": obj_txt,
                    "session_id": sess_id,
                    "turn_id": turn_id,
                    "pointer": f"{sess_id}#{turn_id}" if (sess_id and turn_id) else None,
                    "score": round(sc, 4),
                    "valid_from": vfrom,
                    "confidence": conf,
                }
            )

        scored_eps: list[tuple[float, dict[str, Any]]] = []
        for eid_row, sess_id, turn_id, ptr, gist, ejson, created_at, acc in ep_rows:
            try:
                enames = json.loads(ejson)
            except Exception:
                enames = []
            ep_ppr = sum(ppr.get(norm_to_id.get(_norm(en), -1), 0.0) for en in enames)
            gtoks = set(_tokenize(gist))
            g_ov = len(gtoks & q_toks) / max(1, len(q_toks)) if q_toks else 0.0
            tot = ep_ppr + 0.3 * g_ov
            if tot <= 1e-6:
                continue
            age_days = max(0.0, (now - float(created_at)) / 86400.0)
            decay = math.exp(-age_days / (21.0 * (1.0 + math.log1p(int(acc)))))
            scored_eps.append(
                (
                    tot * decay,
                    {
                        "episode_id": int(eid_row),
                        "session_id": sess_id,
                        "turn_id": int(turn_id),
                        "pointer": ptr,
                        "gist": gist,
                        "score": round(tot * decay, 4),
                    },
                )
            )
        scored_eps.sort(key=lambda item: item[0], reverse=True)
        eps_out = [ep for _, ep in scored_eps[:3]]

        if hit_fact_ids:
            with self._lock:
                self._conn.executemany(
                    "UPDATE facts SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                    [(now, fid) for fid in hit_fact_ids],
                )
                self._conn.commit()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "facts": facts_out,
            "episodes": eps_out,
            "seed_entities": [id_to_name[eid] for eid in seed_weights if eid in id_to_name],
            "latency_ms": elapsed_ms,
        }

    @staticmethod
    def format_memory_context(ppr_result: dict[str, Any]) -> str:
        facts = ppr_result.get("facts") or []
        eps = ppr_result.get("episodes") or []
        if not facts and not eps:
            return ""
        lines: list[str] = []
        if facts:
            lines.append("[Long-Term Temporal Memory]")
            for f in facts:
                ref = f" (ref: {f['pointer']})" if f.get("pointer") else ""
                lines.append(f"- {f['subject']} {f['relation']} {f['object']}{ref}")
        if eps:
            lines.append("[Episodic Pointers (use memory.read_turn if full context needed)]")
            for ep in eps:
                lines.append(f"- {ep['pointer']}: {ep['gist']}")
        return "\n".join(lines)

    @staticmethod
    def _extract_deterministic(text: str) -> tuple[list[tuple[str, str, str]], list[str]]:
        triples: list[tuple[str, str, str]] = []
        entities: list[str] = []

        for m in _REL_VERB_RX.finditer(text):
            s, r, o = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            triples.append((s, r, o))
            entities.extend([s, o])

        for m in _ASSIGN_RX.finditer(text):
            s = m.group(1).strip()
            for _ in range(2):
                s2 = _STOP_SUBJ_PREFIX_RX.sub("", s).strip()
                if s2 == s:
                    break
                s = s2
            o = m.group(2).strip()
            o = re.split(r"\s+(?:and|then|with|while|および|かつ)\s+", o, maxsplit=1)[0].strip().rstrip(".,;)")
            if s and o and len(s) >= 2 and not s.isdigit():
                triples.append((s, "equals", o))
                entities.extend([s, o])

        for m in _COLON_RX.finditer(text):
            s = m.group(1).strip()
            o = m.group(2).strip()
            if s.lower() in ("http", "https", "user", "assistant", "system", "note"):
                continue
            if s and o:
                triples.append((s, "is", o))
                entities.extend([s, o])

        for m in _JA_CFG_RX.finditer(text):
            s, o = m.group(1).strip(), m.group(2).strip()
            if s and o:
                triples.append((s, "configured_to", o))
                entities.extend([s, o])

        for fm in _FILE_REF_RX.findall(text):
            entities.append(fm)

        return triples, entities

    @staticmethod
    def _extract_with_llm(user_text: str, assistant_text: str, core_url: str) -> list[tuple[str, str, str]] | None:
        prompt = (
            "Extract concise durable facts/settings from this exchange as strict JSON: "
            '{"facts":[{"subject":"...","relation":"...","object":"..."}]}. '
            "Only include concrete names, ports, paths, versions, dependencies, or user preferences. Max 5 facts.\n\n"
            f"User: {user_text[:800]}\nAssistant: {assistant_text[:800]}"
        )
        payload = json.dumps(
            {
                "model": "amaterasu-base",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 384,
                "temperature": 0.0,
                "enable_thinking": False,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{core_url.rstrip('/')}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            if raw.lstrip().startswith("data:"):
                chunks = []
                for ln in raw.splitlines():
                    ln = ln.strip()
                    if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
                        continue
                    ev = json.loads(ln[5:].strip())
                    dt = ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content")
                    if dt:
                        chunks.append(dt)
                content = "".join(chunks)
            else:
                obj = json.loads(raw)
                content = ((obj.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            out: list[tuple[str, str, str]] = []
            for f in parsed.get("facts") or []:
                if isinstance(f, dict):
                    s = str(f.get("subject") or "").strip()
                    r = str(f.get("relation") or "").strip()
                    o = str(f.get("object") or "").strip()
                    if s and r and o:
                        out.append((s, r, o))
            return out
        except Exception:
            return None

    def consolidate_turns(
        self, turns: list[dict[str, Any]], core_url: str | None = None
    ) -> dict[str, Any]:
        facts_upserted = 0
        episodes_added = 0
        used_llm = False

        for turn in turns:
            sid = str(turn.get("session_id") or "")
            tid = int(turn.get("turn_id") or 0)
            u_txt = str(turn.get("user") or "")
            a_txt = str(turn.get("assistant") or "")
            combined = f"{u_txt}\n{a_txt}"

            triples, ents = self._extract_deterministic(combined)
            if core_url:
                llm_triples = self._extract_with_llm(u_txt, a_txt, core_url)
                if llm_triples is not None:
                    used_llm = True
                    triples.extend(llm_triples)
                    for s, _, o in llm_triples:
                        ents.extend([s, o])

            seen_t: set[tuple[str, str, str]] = set()
            for s, r, o in triples:
                key = (_norm(s), _norm(r), _norm(o))
                if key in seen_t:
                    continue
                seen_t.add(key)
                self.upsert_fact(
                    s,
                    r,
                    o,
                    session_id=sid or None,
                    turn_id=tid or None,
                    source_snippet=u_txt[:160],
                    co_entities=ents[:8],
                )
                facts_upserted += 1

            u_gist = " ".join(u_txt.strip().split())[:100]
            a_gist = " ".join(a_txt.strip().split())[:100]
            gist = f"U: {u_gist} | A: {a_gist}".strip()
            if sid and tid > 0:
                self.record_episode(sid, tid, gist, ents[:10])
                episodes_added += 1

        return {
            "turns_processed": len(turns),
            "facts_upserted": facts_upserted,
            "episodes_added": episodes_added,
            "used_llm": used_llm,
        }

    def get_timeline(
        self,
        subject: str | None = None,
        include_invalidated: bool = True,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if subject:
            clauses.append("s.norm_name = ?")
            params.append(_norm(subject))
        if not include_invalidated:
            clauses.append("f.valid_until IS NULL")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT f.id, s.name, f.relation, f.object_text, f.session_id, f.turn_id, "
            "f.valid_from, f.valid_until, f.confidence, f.importance, f.access_count "
            f"FROM facts f JOIN entities s ON f.subject_id = s.id {where} "
            "ORDER BY f.id ASC LIMIT ?"
        )
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "fact_id": int(fid),
                "subject": sname,
                "relation": rel,
                "object": obj,
                "session_id": sid,
                "turn_id": tid,
                "valid_from": vf,
                "valid_until": vu,
                "active": vu is None,
                "confidence": conf,
                "importance": imp,
                "access_count": acc,
            }
            for fid, sname, rel, obj, sid, tid, vf, vu, conf, imp, acc in rows
        ]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            ec = self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
            af = self._conn.execute("SELECT COUNT(*) FROM facts WHERE valid_until IS NULL").fetchone()[0]
            tf = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            ed = self._conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            ep = self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        return {
            "entities": int(ec),
            "active_facts": int(af),
            "total_facts": int(tf),
            "edges": int(ed),
            "episodes": int(ep),
            "db_path": str(self.db_path),
        }

    def select_memory_budget(self, query: str, laya: Any = None) -> dict[str, Any]:
        """Jev-Mem System-1 adaptive memory budget selector (0=skip, 2/5/8=PPR top_k)."""
        q = str(query or "").strip()
        if not q:
            return {"top_k": 0, "need_memory": False, "confidence": 1.0, "backend": "rule"}

        low = q.lower()
        if re.fullmatch(
            r"(?:hello|hi|hey|ok|thanks|thank you|こんにちは|こんばんは|おはよう|ありがとう|よろしく)[!！。.\s]*",
            low,
        ):
            return {"top_k": 0, "need_memory": False, "confidence": 0.99, "backend": "rule"}

        budget_criteria = {
            "none": "casual greeting, standalone arithmetic, isolated syntax question with no prior context needed",
            "light": "general coding or factual task referencing a single file or parameter",
            "medium": "follow-up question about ongoing project settings, ports, configuration, or architecture",
            "deep": "recall past decision, session history, timeline, changelog, or multi-hop project entity dependencies",
        }
        top_k_map = {"none": 0, "light": 2, "medium": 5, "deep": 8}

        if laya is not None and getattr(laya, "is_onnx_ready", False):
            res = laya.predict_choice(
                q,
                "Decide how much long-term conversation memory retrieval is needed.",
                budget_criteria,
            )
            lbl = str(res.get("choice") or "medium")
            tk = top_k_map.get(lbl, 5)
            return {
                "top_k": tk,
                "need_memory": tk > 0,
                "confidence": float(res.get("confidence", 0.7)),
                "backend": str(res.get("backend", "laya_onnx")),
            }

        recall_cues = (
            "以前", "さっき", "先週", "前回", "覚えて", "記憶", "設定", "ポート", "構成", "履歴", "仕様",
            "earlier", "previous", "before", "last time", "remember", "recall", "history", "port", "config", "project",
        )
        recall_hits = sum(1 for c in recall_cues if c in low)
        has_ident = bool(re.search(r"[\w./\\-]+\.(?:py|cu|cpp|h|json|md|db)\b|\b[A-Z][a-zA-Z0-9_]{3,}\b", q))
        if recall_hits >= 2:
            tk, conf = 8, 0.92
        elif recall_hits == 1 or has_ident:
            tk, conf = 5, 0.82
        elif len(q) <= 28:
            tk, conf = 0, 0.85
        else:
            tk, conf = 2, 0.65
        return {
            "top_k": tk,
            "need_memory": tk > 0,
            "confidence": conf,
            "backend": "laya_calibrated_fallback" if laya is not None else "jev_mem_heuristic",
        }

    def ingest_salient_spans(
        self,
        session_id: str,
        turn_id: int,
        spans: list[dict[str, Any]],
        laya: Any = None,
        min_prob: float = 0.45,
    ) -> dict[str, Any]:
        """Jev-Mem x GQA Salience ingestion: persist high-attention spans without calling System-2 LLM."""
        facts_upserted = 0
        spans_accepted = 0
        all_ents: list[str] = []

        for sp in spans or []:
            text = str(sp.get("text") or "").strip()
            prob = float(sp.get("prob") or 0.0)
            pos = int(sp.get("pos") or 0)
            if not text or prob < min_prob:
                continue

            triples, ents = self._extract_deterministic(text)
            if laya is not None:
                noul = laya.predict_noul(
                    text,
                    "Does this text span contain a concrete technical fact, identifier, number, configuration, or rule worth storing in long-term memory?",
                )
                if not noul.get("answer", False) and not triples:
                    continue
            elif not triples and not ents and not re.search(r"\d|`|\.", text):
                continue

            spans_accepted += 1
            imp = min(2.0, 1.0 + max(0.0, prob))
            seen_t: set[tuple[str, str, str]] = set()
            for s, r, o in triples:
                key = (_norm(s), _norm(r), _norm(o))
                if key in seen_t:
                    continue
                seen_t.add(key)
                self.upsert_fact(
                    s,
                    r,
                    o,
                    session_id=session_id or None,
                    turn_id=turn_id or None,
                    confidence=min(1.0, 0.6 + 0.4 * prob),
                    importance=imp,
                    source_snippet=f"@pos={pos}: {text[:140]}",
                    co_entities=ents[:8],
                )
                facts_upserted += 1
            all_ents.extend(ents)

        if session_id and turn_id > 0 and spans_accepted > 0:
            joined = " | ".join(str(sp.get("text") or "").strip()[:64] for sp in spans[:3] if sp.get("text"))
            self.record_episode(session_id, turn_id, f"SALIENCE: {joined}"[:200], list(dict.fromkeys(all_ents))[:10])

        return {
            "spans_total": len(spans or []),
            "spans_accepted": spans_accepted,
            "facts_upserted": facts_upserted,
        }

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
