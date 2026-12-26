"""Bounded SQLite-backed background worker with restart recovery, retry, cancel, and TTL cleanup."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from veritas.engine import Engine

log = logging.getLogger("veritas.worker")


class BackgroundWorker:
    def __init__(self, engine: Engine, *, poll_interval_sec: float = 0.25) -> None:
        self.engine = engine
        self.poll_interval_sec = poll_interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        recovered = self.engine.store.recover_interrupted_jobs()
        if recovered:
            log.info("Recovered %d interrupted job(s)", recovered)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="veritas-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def process_one(self) -> bool:
        self.engine.store.cleanup_expired_jobs()
        job = self.engine.store.claim_next_job()
        if job is None:
            return False
        job_id = str(job["job_id"])
        try:
            payload: dict[str, Any] = json.loads(job["payload_json"])
            upload_path = job.get("upload_path")
            self.engine.store.update_job(job_id, progress=0.35)
            media_arg = Path(upload_path) if upload_path and Path(upload_path).is_file() else None
            report = self.engine.analyze(
                media=media_arg,
                media_filename=payload.get("filename"),
                media_type=payload.get("media_type"),
                claim=payload.get("claim"),
                caption=payload.get("caption"),
                language=payload.get("language"),
                as_of=payload.get("as_of"),
                evidence=payload.get("evidence"),
                fusion_policy=payload.get("fusion_policy"),
                use_fixtures=bool(payload.get("use_fixtures", False)),
            )
            self.engine.store.update_job(job_id, state="completed", progress=1.0, result=report.to_dict())
            if upload_path:
                Path(upload_path).unlink(missing_ok=True)
        except Exception as exc:
            attempts = int(job["attempts"])
            max_retries = int(job["max_retries"])
            if attempts < max_retries:
                self.engine.store.update_job(job_id, state="queued", progress=0.0, error=f"retry_{attempts}:{exc}")
            else:
                self.engine.store.update_job(job_id, state="failed", progress=1.0, error=str(exc))
                if job.get("upload_path"):
                    Path(job["upload_path"]).unlink(missing_ok=True)
        return True

    def _loop(self) -> None:
        while not self._stop.is_set():
            did_work = self.process_one()
            if not did_work:
                time.sleep(self.poll_interval_sec)
