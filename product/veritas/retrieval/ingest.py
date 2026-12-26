"""Document and media-provenance ingestion helpers for JSONL and plain-text sources."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from veritas.retrieval.store import VeritasStore


def ingest_jsonl(store: VeritasStore, path: Path, *, is_fixture: bool = False) -> dict[str, int]:
    docs = 0
    passages = 0
    media = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec: dict[str, Any] = json.loads(line)
            if rec.get("record_type") == "media_provenance":
                store.upsert_media_provenance(
                    asset_id=str(rec["asset_id"]),
                    sha256=str(rec["sha256"]),
                    dhash=str(rec["dhash"]),
                    phash=str(rec["phash"]),
                    earliest_published_at=rec.get("earliest_published_at"),
                    source_url=rec.get("source_url"),
                    publisher=rec.get("publisher"),
                    original_caption=rec.get("original_caption"),
                    original_event=rec.get("original_event"),
                    original_location=rec.get("original_location"),
                    is_fixture=is_fixture or bool(rec.get("is_fixture", False)),
                    metadata=rec.get("metadata"),
                )
                media += 1
                continue
            p_list = rec.get("passages")
            if not p_list and rec.get("text"):
                p_list = [{"passage_id": rec.get("passage_id") or f"{rec['source_id']}_p1", "text": rec["text"], "duplicate_group": rec.get("duplicate_group"), "structured_facts": rec.get("structured_facts")}]
            n_p = store.upsert_document(
                source_id=str(rec["source_id"]),
                title=str(rec.get("title") or ""),
                canonical_url=rec.get("canonical_url"),
                publisher=str(rec.get("publisher") or "unknown"),
                published_at=rec.get("published_at"),
                retrieved_at=rec.get("retrieved_at"),
                language=str(rec.get("language") or "en"),
                source_family=str(rec.get("source_family") or rec.get("publisher") or "unknown"),
                origin=str(rec.get("origin") or ("local_fixture" if is_fixture else "human_curated")),
                is_fixture=is_fixture or bool(rec.get("is_fixture", False)),
                passages=p_list or [],
                metadata=rec.get("metadata"),
            )
            docs += 1
            passages += n_p
    return {"documents": docs, "passages": passages, "media_provenance": media}


def ingest_text_file(
    store: VeritasStore,
    path: Path,
    *,
    source_id: str,
    title: str | None = None,
    publisher: str = "local_text",
    published_at: str | None = None,
    language: str = "en",
    canonical_url: str | None = None,
    is_fixture: bool = False,
) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 15]
    if not paras:
        paras = [text.strip()]
    passages = [{"passage_id": f"{source_id}_p{i+1}", "text": p} for i, p in enumerate(paras) if p]
    n_p = store.upsert_document(
        source_id=source_id,
        title=title or path.stem,
        canonical_url=canonical_url,
        publisher=publisher,
        published_at=published_at,
        language=language,
        source_family=publisher,
        origin="local_fixture" if is_fixture else "human_curated",
        is_fixture=is_fixture,
        passages=passages,
    )
    return {"documents": 1, "passages": n_p, "media_provenance": 0}
