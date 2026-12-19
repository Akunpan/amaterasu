# -*- coding: utf-8 -*-
"""AMATERASU Local Automations & Idle Backlog Task Queue (zero-dependency recurring jobs + autonomous queue)."""
from __future__ import annotations

import datetime
import json
import os
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    if path.exists():
        with suppress(Exception):
            return json.loads(path.read_text(encoding="utf-8"))
    return default


class TaskQueueManager:
    """Persistent backlog queue executed autonomously when the harness & GPU are idle."""

    def __init__(self, data_dir: Path, harness: Any, resident: Any = None, scheduler: Any = None) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "task_queue.json"
        self.harness = harness
        self.resident = resident
        self.scheduler = scheduler
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        raw = _read_json(self.path, [])
        if not isinstance(raw, list):
            return []
        for it in raw:
            if isinstance(it, dict) and it.get("status") == "running":
                it["status"] = "pending"  # recover interrupted run on restart
        return [it for it in raw if isinstance(it, dict)]

    def _save_locked(self) -> None:
        _atomic_write_json(self.path, self._items[-200:])

    def enqueue(
        self,
        sb_id: str,
        task: str,
        workdir: str = ".",
        priority: int = 0,
        max_steps: int = 16,
        source: str = "manual",
        automation_id: str | None = None,
    ) -> dict[str, Any]:
        txt = str(task or "").strip()
        if not txt:
            raise ValueError("task is required")
        item: dict[str, Any] = {
            "queue_id": f"q_{int(time.time())}_{uuid.uuid4().hex[:6]}",
            "sandbox_id": str(sb_id or "sb_default"),
            "task": txt,
            "workdir": str(workdir or "."),
            "priority": int(priority),
            "max_steps": max(1, min(32, int(max_steps or 16))),
            "source": str(source or "manual"),
            "automation_id": automation_id,
            "status": "pending",
            "created_at": round(time.time(), 3),
            "started_at": None,
            "finished_at": None,
            "task_id": None,
            "summary": "",
            "files_changed": [],
            "has_diff": False,
            "error": None,
        }
        with self._lock:
            self._items.append(item)
            self._save_locked()
        return dict(item)

    def list_items(self, sb_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(x) for x in self._items if (sb_id is None or x.get("sandbox_id") == sb_id)]
        items.sort(key=lambda x: (0 if x["status"] == "running" else (1 if x["status"] == "pending" else 2), -int(x.get("priority", 0)), -float(x.get("created_at", 0.0))))
        return items[: max(1, int(limit))]

    def cancel(self, queue_id: str, sb_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            for it in self._items:
                if it.get("queue_id") == queue_id and (sb_id is None or it.get("sandbox_id") == sb_id):
                    if it.get("status") != "pending":
                        return {"ok": False, "error": f"Cannot cancel item in status '{it.get('status')}'"}
                    it["status"] = "cancelled"
                    it["finished_at"] = round(time.time(), 3)
                    self._save_locked()
                    return {"ok": True, "queue_id": queue_id, "status": "cancelled"}
        return {"ok": False, "error": f"Queue item not found: {queue_id}"}

    def pop_next_pending(self) -> dict[str, Any] | None:
        if self.scheduler is not None and hasattr(self.scheduler, "has_waiting_high") and self.scheduler.has_waiting_high():
            return None
        with self._lock:
            cands = [x for x in self._items if x.get("status") == "pending"]
            if not cands:
                return None
            cands.sort(key=lambda x: (-int(x.get("priority", 0)), float(x.get("created_at", 0.0))))
            chosen = cands[0]
            # Skip if sandbox already has an active harness task
            if getattr(self.harness, "_active", None) and chosen["sandbox_id"] in self.harness._active:
                return None
            chosen["status"] = "running"
            chosen["started_at"] = round(time.time(), 3)
            self._save_locked()
            return dict(chosen)

    def run_next_if_idle(self, on_complete: Any = None) -> dict[str, Any] | None:
        item = self.pop_next_pending()
        if item is None:
            return None
        qid = item["queue_id"]
        try:
            if self.resident is not None and hasattr(self.resident, "gpu_request"):
                with self.resident.gpu_request():
                    meta = self.harness.run_task(
                        item["sandbox_id"], item["task"], lambda _e, _d: None,
                        workdir=item["workdir"], max_steps=item["max_steps"],
                    )
            else:
                meta = self.harness.run_task(
                    item["sandbox_id"], item["task"], lambda _e, _d: None,
                    workdir=item["workdir"], max_steps=item["max_steps"],
                )
            with self._lock:
                for it in self._items:
                    if it.get("queue_id") == qid:
                        it["status"] = "completed" if meta.get("status") == "completed" else "failed"
                        it["finished_at"] = round(time.time(), 3)
                        it["task_id"] = meta.get("task_id")
                        it["summary"] = str(meta.get("summary") or "")[:1000]
                        it["files_changed"] = list(meta.get("files_changed") or [])
                        it["has_diff"] = bool(meta.get("has_diff", False))
                        it["error"] = meta.get("error")
                        res_item = dict(it)
                        break
                else:
                    res_item = dict(item)
                self._save_locked()
        except Exception as exc:
            with self._lock:
                for it in self._items:
                    if it.get("queue_id") == qid:
                        it["status"] = "failed"
                        it["finished_at"] = round(time.time(), 3)
                        it["error"] = str(exc)
                        res_item = dict(it)
                        break
                else:
                    res_item = dict(item)
                self._save_locked()
        if callable(on_complete):
            with suppress(Exception):
                on_complete(res_item)
        return res_item


class AutomationScheduler:
    """Zero-dependency local recurring job scheduler feeding into TaskQueueManager."""

    def __init__(self, data_dir: Path, queue_mgr: TaskQueueManager, poll_sec: float = 5.0) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_path = self.data_dir / "automations.json"
        self.runs_path = self.data_dir / "automation_runs.jsonl"
        self.queue_mgr = queue_mgr
        self.poll_sec = max(0.05, float(poll_sec))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._jobs: list[dict[str, Any]] = self._load_jobs()

    def _load_jobs(self) -> list[dict[str, Any]]:
        raw = _read_json(self.jobs_path, [])
        return [j for j in raw if isinstance(j, dict)] if isinstance(raw, list) else []

    def _save_jobs_locked(self) -> None:
        _atomic_write_json(self.jobs_path, self._jobs)

    def add_job(
        self,
        name: str,
        task: str,
        sb_id: str = "sb_default",
        interval_sec: int | None = None,
        daily_hhmm: str | None = None,
        workdir: str = ".",
        enabled: bool = True,
    ) -> dict[str, Any]:
        nm, tk = str(name or "").strip(), str(task or "").strip()
        if not nm or not tk:
            raise ValueError("name and task are required")
        iv = int(interval_sec) if interval_sec is not None else None
        hhmm = str(daily_hhmm or "").strip() or None
        if iv is None and hhmm is None:
            iv = 3600
        if iv is not None and iv < 10:
            iv = 10
        job: dict[str, Any] = {
            "job_id": f"auto_{uuid.uuid4().hex[:8]}",
            "name": nm[:80],
            "sandbox_id": str(sb_id or "sb_default"),
            "task": tk,
            "workdir": str(workdir or "."),
            "interval_sec": iv,
            "daily_hhmm": hhmm,
            "enabled": bool(enabled),
            "created_at": round(time.time(), 3),
            "last_run_at": 0.0,
            "last_run_day": "",
            "run_count": 0,
        }
        with self._lock:
            self._jobs.append(job)
            self._save_jobs_locked()
        return dict(job)

    def list_jobs(self, sb_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs if (sb_id is None or j.get("sandbox_id") == sb_id)]

    def toggle_job(self, job_id: str, enabled: bool) -> dict[str, Any]:
        with self._lock:
            for j in self._jobs:
                if j.get("job_id") == job_id:
                    j["enabled"] = bool(enabled)
                    self._save_jobs_locked()
                    return {"ok": True, "job": dict(j)}
        return {"ok": False, "error": f"Job not found: {job_id}"}

    def delete_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j.get("job_id") != job_id]
            if len(self._jobs) == before:
                return {"ok": False, "error": f"Job not found: {job_id}"}
            self._save_jobs_locked()
        return {"ok": True, "job_id": job_id, "deleted": True}

    def trigger_now(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = next((dict(j) for j in self._jobs if j.get("job_id") == job_id), None)
        if job is None:
            return {"ok": False, "error": f"Job not found: {job_id}"}
        q_item = self.queue_mgr.enqueue(
            job["sandbox_id"], job["task"], workdir=job.get("workdir", "."),
            priority=5, source=f"automation:{job['name']}", automation_id=job_id,
        )
        return {"ok": True, "job_id": job_id, "queue_item": q_item}

    def _record_run(self, res_item: dict[str, Any]) -> None:
        aid = res_item.get("automation_id")
        if not aid:
            return
        rec = {
            "ts": round(time.time(), 3),
            "job_id": aid,
            "queue_id": res_item.get("queue_id"),
            "task_id": res_item.get("task_id"),
            "status": res_item.get("status"),
            "summary": str(res_item.get("summary") or "")[:600],
            "files_changed": res_item.get("files_changed") or [],
            "error": res_item.get("error"),
        }
        with self._lock:
            with self.runs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def list_runs(self, job_id: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        if not self.runs_path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self._lock:
            for ln in self.runs_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                with suppress(Exception):
                    r = json.loads(ln)
                    if job_id is None or r.get("job_id") == job_id:
                        out.append(r)
        return list(reversed(out[-max(1, int(limit)):]))

    def tick(self, now_ts: float | None = None) -> dict[str, Any]:
        """Single scheduler step: enqueue due automations and execute 1 idle queued task if available."""
        now = time.time() if now_ts is None else float(now_ts)
        dt_now = datetime.datetime.fromtimestamp(now)
        day_str, hhmm_now = dt_now.strftime("%Y-%m-%d"), dt_now.strftime("%H:%M")
        enqueued: list[str] = []
        with self._lock:
            dirty = False
            for j in self._jobs:
                if not j.get("enabled"):
                    continue
                due = False
                if j.get("daily_hhmm"):
                    if hhmm_now >= str(j["daily_hhmm"]) and j.get("last_run_day") != day_str:
                        due = True
                elif j.get("interval_sec"):
                    if (now - float(j.get("last_run_at") or 0.0)) >= float(j["interval_sec"]):
                        due = True
                if due:
                    j["last_run_at"] = round(now, 3)
                    j["last_run_day"] = day_str
                    j["run_count"] = int(j.get("run_count") or 0) + 1
                    dirty = True
                    enqueued.append(j["job_id"])
                    self.queue_mgr.enqueue(
                        j["sandbox_id"], j["task"], workdir=j.get("workdir", "."),
                        priority=1, source=f"automation:{j['name']}", automation_id=j["job_id"],
                    )
            if dirty:
                self._save_jobs_locked()
        ran = self.queue_mgr.run_next_if_idle(on_complete=self._record_run)
        return {"enqueued_jobs": enqueued, "ran_queue_id": ran.get("queue_id") if ran else None}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        def _loop() -> None:
            while not self._stop.is_set():
                with suppress(Exception):
                    self.tick()
                self._stop.wait(timeout=self.poll_sec)
        self._thread = threading.Thread(target=_loop, name="amaterasu-automations", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
