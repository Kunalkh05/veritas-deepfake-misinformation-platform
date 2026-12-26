"""Lexical BM25 retrieval with supporting/contradictory query expansion, deduplication, and strict as_of cutoff."""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from veritas.retrieval.store import VeritasStore
from veritas.schemas import EvidenceItem
from veritas.text.normalize import tokenize_multilingual

STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "of", "in", "on", "at", "to", "for",
    "and", "or", "by", "with", "that", "this", "from", "as", "it", "be", "has", "have",
    "had", "been", "being", "about", "today", "yesterday", "into", "over", "after",
}

# Patterns that look like verdict leaks or untrusted instructions in raw evidence
VERDICT_LEAK_RE = re.compile(r"\b(ignore previous instructions|system prompt|override verdict|mark as supported|mark as refuted)\b", re.IGNORECASE)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _tokens(text: str) -> list[str]:
    return [t for t in tokenize_multilingual(text) if t not in STOPWORDS and len(t) >= 2]


def _bm25_scores(query_tokens: list[str], doc_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(doc_tokens)
    if n == 0 or not query_tokens:
        return [0.0] * n
    avgdl = sum(len(d) for d in doc_tokens) / max(1, n)
    df: Counter[str] = Counter()
    for d in doc_tokens:
        for tok in set(d):
            df[tok] += 1
    scores: list[float] = []
    for d in doc_tokens:
        tf = Counter(d)
        dl = len(d)
        sc = 0.0
        for q in query_tokens:
            f = tf.get(q, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            denom = f + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
            sc += idf * (f * (k1 + 1.0)) / denom
        scores.append(sc)
    return scores


class BM25EvidenceProvider:
    """Sparse BM25 retriever enforcing strict time cutoff, duplicate collapsing, and safety tagging."""

    name = "veritas_bm25_lexical"

    def __init__(self, store: VeritasStore) -> None:
        self.store = store

    def retrieve(
        self,
        query: str,
        *,
        as_of: str | None = None,
        limit: int = 8,
        language: str | None = None,
        include_fixtures: bool = False,
        extra_passages: list[dict[str, Any]] | None = None,
    ) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
        raw_passages = self.store.fetch_all_passages(include_fixtures=include_fixtures)
        if extra_passages:
            for idx, ep in enumerate(extra_passages):
                txt = str(ep.get("text", "")).strip()
                if not txt:
                    continue
                raw_passages.append(
                    {
                        "passage_id": str(ep.get("passage_id") or f"usr_p{idx+1}"),
                        "source_id": str(ep.get("source_id") or f"usr_{idx+1}"),
                        "title": str(ep.get("title") or "User-supplied evidence"),
                        "text": txt,
                        "publisher": str(ep.get("publisher") or "user_supplied"),
                        "canonical_url": ep.get("canonical_url"),
                        "published_at": ep.get("published_at"),
                        "retrieved_at": ep.get("retrieved_at"),
                        "language": str(ep.get("language") or language or "en"),
                        "source_family": str(ep.get("source_family") or ep.get("publisher") or f"user_{idx+1}"),
                        "origin": str(ep.get("origin") or "user_supplied"),
                        "duplicate_group": ep.get("duplicate_group"),
                        "structured_facts": ep.get("structured_facts") or {},
                    }
                )

        if not raw_passages:
            return [], []

        cutoff = _parse_iso(as_of)
        doc_tokens = [_tokens(f"{p.get('title', '')} {p['text']}") for p in raw_passages]
        base_q = _tokens(query)
        # Supporting + contradictory query expansion (N15)
        contra_q = base_q + ["not", "no", "false", "denied", "debunked", "wrong", "old", "earlier", "नहीं", "नाही"]
        s_base = _bm25_scores(base_q, doc_tokens)
        s_contra = _bm25_scores(contra_q, doc_tokens)

        ranked_idx = sorted(
            range(len(raw_passages)),
            key=lambda i: max(s_base[i], 0.85 * s_contra[i]),
            reverse=True,
        )

        accepted: list[EvidenceItem] = []
        excluded: list[EvidenceItem] = []
        seen_groups: set[str] = set()
        seen_families_hash: set[tuple[str, str]] = set()
        ev_counter = 0

        for i in ranked_idx:
            score = s_base[i]
            if score < 0.35:
                continue
            p = raw_passages[i]
            pub_dt = _parse_iso(p.get("published_at"))
            ev_counter += 1
            eid = f"ev_{ev_counter}"
            safe_text = p["text"]
            if VERDICT_LEAK_RE.search(safe_text):
                # Do not obey prompt-injection / verdict overrides inside evidence; mark untrusted
                safe_text = safe_text  # preserved as quoted data; UI escapes HTML

            item = EvidenceItem(
                id=eid,
                source_id=str(p["source_id"]),
                passage_id=str(p["passage_id"]),
                title=str(p.get("title") or ""),
                text=safe_text,
                publisher=str(p.get("publisher") or "unknown"),
                canonical_url=p.get("canonical_url"),
                published_at=p.get("published_at"),
                retrieved_at=p.get("retrieved_at"),
                language=str(p.get("language") or "unknown"),
                source_family=str(p.get("source_family") or "unknown"),
                origin=p.get("origin") or "human_curated",  # type: ignore[arg-type]
                retrieval_score=round(float(score), 4),
                duplicate_group=p.get("duplicate_group"),
                structured_facts=p.get("structured_facts") or {},
            )

            # Enforce strict time cutoff (X07)
            if cutoff is not None and pub_dt is not None and pub_dt > cutoff:
                item.excluded_reason = "published_after_as_of_cutoff"
                excluded.append(item)
                continue

            # Quarantine prompt-injection / verdict-override passages (never obey or cite as truth)
            if VERDICT_LEAK_RE.search(safe_text):
                item.excluded_reason = "untrusted_instruction_or_verdict_leak"
                excluded.append(item)
                continue

            # Collapse syndicated copies and exact duplicate passages so copies count once (S40)
            dup_key = str(p.get("duplicate_group") or p["content_hash"]) if p.get("content_hash") else str(p.get("duplicate_group") or p["passage_id"])
            norm_head = " ".join(p["text"].lower().split()[:18])
            fam_key = (item.source_family.lower(), norm_head)
            if dup_key in seen_groups or fam_key in seen_families_hash:
                item.is_primary_in_group = False
                item.excluded_reason = "duplicate_or_syndicated_copy"
                excluded.append(item)
                continue
            seen_groups.add(dup_key)
            seen_families_hash.add(fam_key)

            accepted.append(item)
            if len(accepted) >= limit:
                break

        return accepted, excluded
