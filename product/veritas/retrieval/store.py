"""SQLite durable store for evidence documents, passages, media provenance, and jobs."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VeritasStore:
    """Thread-safe SQLite store with WAL mode, strict isolation, and durable job lifecycle."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init_schema(self) -> None:
        with self._lock:
            con = self._connect()
            try:
                con.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        source_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL DEFAULT '',
                        canonical_url TEXT,
                        publisher TEXT NOT NULL DEFAULT 'unknown',
                        published_at TEXT,
                        retrieved_at TEXT NOT NULL,
                        language TEXT NOT NULL DEFAULT 'en',
                        source_family TEXT NOT NULL DEFAULT 'unknown',
                        origin TEXT NOT NULL DEFAULT 'human_curated',
                        is_fixture INTEGER NOT NULL DEFAULT 0,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    );
                    CREATE TABLE IF NOT EXISTS passages (
                        passage_id TEXT PRIMARY KEY,
                        source_id TEXT NOT NULL,
                        text TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        duplicate_group TEXT,
                        structured_json TEXT NOT NULL DEFAULT '{}',
                        is_fixture INTEGER NOT NULL DEFAULT 0,
                        FOREIGN KEY (source_id) REFERENCES documents(source_id) ON DELETE CASCADE
                    );
                    CREATE INDEX IF NOT EXISTS idx_passages_source ON passages(source_id);
                    CREATE INDEX IF NOT EXISTS idx_passages_hash ON passages(content_hash);

                    CREATE TABLE IF NOT EXISTS media_provenance (
                        asset_id TEXT PRIMARY KEY,
                        sha256 TEXT NOT NULL,
                        dhash TEXT NOT NULL,
                        phash TEXT NOT NULL,
                        earliest_published_at TEXT,
                        source_url TEXT,
                        publisher TEXT,
                        original_caption TEXT,
                        original_event TEXT,
                        original_location TEXT,
                        is_fixture INTEGER NOT NULL DEFAULT 0,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    );
                    CREATE INDEX IF NOT EXISTS idx_media_sha ON media_provenance(sha256);

                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        owner_token_hash TEXT NOT NULL,
                        idempotency_key TEXT,
                        state TEXT NOT NULL,
                        progress REAL NOT NULL DEFAULT 0.0,
                        payload_json TEXT NOT NULL,
                        upload_path TEXT,
                        result_json TEXT,
                        error TEXT,
                        attempts INTEGER NOT NULL DEFAULT 0,
                        max_retries INTEGER NOT NULL DEFAULT 2,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
                    CREATE INDEX IF NOT EXISTS idx_jobs_idem ON jobs(idempotency_key, owner_token_hash);
                    """
                )
                # Persist the revision in the same transaction as each evidence write.
                # A job update must not invalidate an index in every worker.
                con.execute("CREATE TABLE IF NOT EXISTS evidence_version (id INTEGER PRIMARY KEY, rev INTEGER NOT NULL)")
                con.execute("INSERT OR IGNORE INTO evidence_version VALUES (1, 0)")
                for table in ("passages", "documents"):
                    for action in ("INSERT", "UPDATE", "DELETE"):
                        con.execute(
                            f"CREATE TRIGGER IF NOT EXISTS bump_{table}_{action} AFTER {action} ON {table} "
                            "BEGIN UPDATE evidence_version SET rev = rev + 1 WHERE id = 1; END"
                        )
                con.commit()
            finally:
                con.close()

    def evidence_revision(self) -> int:
        with self._lock:
            con = self._connect()
            try:
                return int(con.execute("SELECT rev FROM evidence_version WHERE id = 1").fetchone()[0])
            finally:
                con.close()

    def upsert_document(
        self,
        *,
        source_id: str,
        passages: list[dict[str, Any]],
        title: str = "",
        canonical_url: str | None = None,
        publisher: str = "unknown",
        published_at: str | None = None,
        retrieved_at: str | None = None,
        language: str = "en",
        source_family: str = "unknown",
        origin: str = "human_curated",
        is_fixture: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        ret_at = retrieved_at or utcnow_iso()
        with self._lock:
            con = self._connect()
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO documents
                    (source_id, title, canonical_url, publisher, published_at, retrieved_at,
                     language, source_family, origin, is_fixture, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source_id,
                        title,
                        canonical_url,
                        publisher,
                        published_at,
                        ret_at,
                        language,
                        source_family,
                        origin,
                        1 if is_fixture else 0,
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
                inserted = 0
                for idx, p in enumerate(passages):
                    text = str(p.get("text", "")).strip()
                    if not text:
                        continue
                    pid = str(p.get("passage_id") or f"{source_id}_p{idx+1}")
                    norm_key = " ".join(text.lower().split())
                    chash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:16]
                    dup_group = str(p.get("duplicate_group") or f"dup_{chash}")
                    con.execute(
                        """
                        INSERT OR REPLACE INTO passages
                        (passage_id, source_id, text, content_hash, duplicate_group, structured_json, is_fixture)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            pid,
                            source_id,
                            text,
                            chash,
                            dup_group,
                            json.dumps(p.get("structured_facts") or {}, ensure_ascii=False),
                            1 if is_fixture else 0,
                        ),
                    )
                    inserted += 1
                con.commit()
                return inserted
            finally:
                con.close()

    def fetch_all_passages(self, *, include_fixtures: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            con = self._connect()
            try:
                if include_fixtures:
                    sql = """
                        SELECT p.passage_id, p.source_id, p.text, p.content_hash, p.duplicate_group,
                               p.structured_json, p.is_fixture,
                               d.title, d.canonical_url, d.publisher, d.published_at, d.retrieved_at,
                               d.language, d.source_family, d.origin
                        FROM passages p
                        JOIN documents d ON d.source_id = p.source_id
                    """
                    rows = con.execute(sql).fetchall()
                else:
                    sql = """
                        SELECT p.passage_id, p.source_id, p.text, p.content_hash, p.duplicate_group,
                               p.structured_json, p.is_fixture,
                               d.title, d.canonical_url, d.publisher, d.published_at, d.retrieved_at,
                               d.language, d.source_family, d.origin
                        FROM passages p
                        JOIN documents d ON d.source_id = p.source_id
                        WHERE p.is_fixture = 0 AND d.is_fixture = 0
                    """
                    rows = con.execute(sql).fetchall()
                out: list[dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    item["structured_facts"] = json.loads(item.pop("structured_json") or "{}")
                    out.append(item)
                return out
            finally:
                con.close()

    def upsert_media_provenance(
        self,
        *,
        asset_id: str,
        sha256: str,
        dhash: str,
        phash: str,
        earliest_published_at: str | None = None,
        source_url: str | None = None,
        publisher: str | None = None,
        original_caption: str | None = None,
        original_event: str | None = None,
        original_location: str | None = None,
        is_fixture: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            con = self._connect()
            try:
                con.execute(
                    """
                    INSERT OR REPLACE INTO media_provenance
                    (asset_id, sha256, dhash, phash, earliest_published_at, source_url, publisher,
                     original_caption, original_event, original_location, is_fixture, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        asset_id,
                        sha256,
                        dhash,
                        phash,
                        earliest_published_at,
                        source_url,
                        publisher,
                        original_caption,
                        original_event,
                        original_location,
                        1 if is_fixture else 0,
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
                con.commit()
            finally:
                con.close()

    def list_media_provenance(self, *, include_fixtures: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            con = self._connect()
            try:
                if include_fixtures:
                    rows = con.execute("SELECT * FROM media_provenance").fetchall()
                else:
                    rows = con.execute("SELECT * FROM media_provenance WHERE is_fixture = 0").fetchall()
                return [dict(r) for r in rows]
            finally:
                con.close()

    def stats(self) -> dict[str, int]:
        with self._lock:
            con = self._connect()
            try:
                docs = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                passages = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
                live_passages = con.execute("SELECT COUNT(*) FROM passages WHERE is_fixture = 0").fetchone()[0]
                media = con.execute("SELECT COUNT(*) FROM media_provenance").fetchone()[0]
                jobs = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
                return {
                    "documents": int(docs),
                    "passages": int(passages),
                    "live_passages": int(live_passages),
                    "media_provenance": int(media),
                    "jobs": int(jobs),
                }
            finally:
                con.close()

    # ---- Job lifecycle ----
    def create_job(
        self,
        *,
        owner_token_hash: str,
        payload: dict[str, Any],
        upload_path: str | None = None,
        idempotency_key: str | None = None,
        max_retries: int = 2,
        ttl_minutes: int = 60,
    ) -> dict[str, Any]:
        with self._lock:
            con = self._connect()
            try:
                if idempotency_key:
                    existing = con.execute(
                        "SELECT * FROM jobs WHERE idempotency_key = ? AND owner_token_hash = ? AND state != 'cancelled'",
                        (idempotency_key, owner_token_hash),
                    ).fetchone()
                    if existing is not None:
                        return dict(existing)
                job_id = f"job_{uuid.uuid4().hex[:16]}"
                now = datetime.now(timezone.utc)
                expires = now + timedelta(minutes=ttl_minutes)
                con.execute(
                    """
                    INSERT INTO jobs
                    (job_id, owner_token_hash, idempotency_key, state, progress, payload_json,
                     upload_path, attempts, max_retries, created_at, updated_at, expires_at)
                    VALUES (?, ?, ?, 'queued', 0.0, ?, ?, 0, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        owner_token_hash,
                        idempotency_key,
                        json.dumps(payload, ensure_ascii=False),
                        upload_path,
                        max_retries,
                        now.isoformat(),
                        now.isoformat(),
                        expires.isoformat(),
                    ),
                )
                con.commit()
                row = con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return dict(row)
            finally:
                con.close()

    def get_job(self, job_id: str, owner_token_hash: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            con = self._connect()
            try:
                if owner_token_hash is not None:
                    row = con.execute(
                        "SELECT * FROM jobs WHERE job_id = ? AND owner_token_hash = ?",
                        (job_id, owner_token_hash),
                    ).fetchone()
                else:
                    row = con.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                return dict(row) if row is not None else None
            finally:
                con.close()

    def claim_next_job(self) -> dict[str, Any] | None:
        with self._lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT * FROM jobs WHERE state = 'queued' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    return None
                now = utcnow_iso()
                con.execute(
                    "UPDATE jobs SET state = 'running', progress = 0.1, attempts = attempts + 1, updated_at = ? WHERE job_id = ? AND state = 'queued'",
                    (now, row["job_id"]),
                )
                con.commit()
                updated = con.execute("SELECT * FROM jobs WHERE job_id = ?", (row["job_id"],)).fetchone()
                return dict(updated) if updated is not None else None
            finally:
                con.close()

    def update_job(
        self,
        job_id: str,
        *,
        state: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            con = self._connect()
            try:
                cur = con.execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
                if cur is None:
                    return
                # Do not overwrite a cancelled job with completed
                if cur["state"] == "cancelled" and state in ("running", "completed"):
                    return
                fields: list[str] = ["updated_at = ?"]
                vals: list[Any] = [utcnow_iso()]
                if state is not None:
                    fields.append("state = ?")
                    vals.append(state)
                if progress is not None:
                    fields.append("progress = ?")
                    vals.append(progress)
                if result is not None:
                    fields.append("result_json = ?")
                    vals.append(json.dumps(result, ensure_ascii=False))
                if error is not None:
                    fields.append("error = ?")
                    vals.append(error[:500])
                vals.append(job_id)
                con.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", vals)
                con.commit()
            finally:
                con.close()

    def cancel_job(self, job_id: str, owner_token_hash: str) -> bool:
        with self._lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT state, upload_path FROM jobs WHERE job_id = ? AND owner_token_hash = ?",
                    (job_id, owner_token_hash),
                ).fetchone()
                if row is None:
                    return False
                con.execute(
                    "UPDATE jobs SET state = 'cancelled', updated_at = ? WHERE job_id = ?",
                    (utcnow_iso(), job_id),
                )
                con.commit()
                up = row["upload_path"]
                if up:
                    Path(up).unlink(missing_ok=True)
                return True
            finally:
                con.close()

    def delete_job(self, job_id: str, owner_token_hash: str) -> bool:
        with self._lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT upload_path FROM jobs WHERE job_id = ? AND owner_token_hash = ?",
                    (job_id, owner_token_hash),
                ).fetchone()
                if row is None:
                    return False
                up = row["upload_path"]
                con.execute("DELETE FROM jobs WHERE job_id = ? AND owner_token_hash = ?", (job_id, owner_token_hash))
                con.commit()
                if up:
                    Path(up).unlink(missing_ok=True)
                return True
            finally:
                con.close()

    def recover_interrupted_jobs(self) -> int:
        """On restart, re-queue running jobs within retry budget or explicitly fail them."""
        with self._lock:
            con = self._connect()
            try:
                rows = con.execute("SELECT job_id, attempts, max_retries FROM jobs WHERE state = 'running'").fetchall()
                now = utcnow_iso()
                for r in rows:
                    if int(r["attempts"]) < int(r["max_retries"]):
                        con.execute(
                            "UPDATE jobs SET state = 'queued', progress = 0.0, updated_at = ?, error = 'requeued_after_restart' WHERE job_id = ?",
                            (now, r["job_id"]),
                        )
                    else:
                        con.execute(
                            "UPDATE jobs SET state = 'failed', updated_at = ?, error = 'interrupted_on_restart_retries_exhausted' WHERE job_id = ?",
                            (now, r["job_id"]),
                        )
                con.commit()
                return len(rows)
            finally:
                con.close()

    def cleanup_expired_jobs(self) -> int:
        with self._lock:
            con = self._connect()
            try:
                now = utcnow_iso()
                rows = con.execute("SELECT job_id, upload_path FROM jobs WHERE expires_at < ?", (now,)).fetchall()
                for r in rows:
                    if r["upload_path"]:
                        Path(r["upload_path"]).unlink(missing_ok=True)
                con.execute("DELETE FROM jobs WHERE expires_at < ?", (now,))
                con.commit()
                return len(rows)
            finally:
                con.close()
