"""Build hybrid BM25 + word/bigram TF-IDF reranked top-5 retrieval cache for AVeriTeC.

Preserves exact Veritas `as_of` cutoff, verdict-leak exclusion, duplicate_group dedup,
and source_family dedup from `build_bm25_retrieval_cache`.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from veritas.retrieval.bm25 import _parse_iso, _tokens
from veritas.training.train_news import VERDICT_LEAK_RE


def build_hybrid_cache(
    corpus_path: Path,
    claims_path: Path,
    out_cache_path: Path,
    *,
    bm25_k: int = 25,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    claims = [json.loads(l) for l in claims_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    n_docs = len(raw_passages)
    doc_lens: list[int] = []
    pub_dts: list[datetime | None] = []
    is_leak: list[bool] = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_texts: list[str] = []

    for idx, p in enumerate(raw_passages):
        full_txt = f"{p.get('title', '')} {p['text']}".strip()
        doc_texts.append(full_txt)
        toks = _tokens(full_txt)
        doc_lens.append(len(toks))
        pub_dts.append(_parse_iso(p.get("published_at")))
        is_leak.append(bool(VERDICT_LEAK_RE.search(p["text"])))
        tf = Counter(toks)
        for tok, freq in tf.items():
            postings[tok].append((idx, freq))

    avgdl = sum(doc_lens) / max(1, n_docs)
    idf: dict[str, float] = {
        tok: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
        for tok, plist in postings.items()
    }
    contra_extra = ["not", "no", "false", "denied", "debunked", "wrong", "old", "earlier"]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=45000, sublinear_tf=True)
    tfidf_corpus = vec.fit_transform(doc_texts)
    claim_vecs = vec.transform([c["claim"] for c in claims])

    def _score_query(q_toks: list[str]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for q in q_toks:
            plist = postings.get(q)
            if not plist:
                continue
            q_idf = idf[q]
            for di, f in plist:
                denom = f + k1 * (1.0 - b + b * doc_lens[di] / max(1.0, avgdl))
                scores[di] += q_idf * (f * (k1 + 1.0)) / denom
        return scores

    recall_hits: dict[str, list[int]] = defaultdict(list)
    out_lines: list[str] = []
    for ci, rec in enumerate(claims):
        cutoff = _parse_iso(rec.get("as_of"))
        base_q = _tokens(rec["claim"])
        s_base = _score_query(base_q)
        s_contra = _score_query(base_q + contra_extra)
        cand_ids = [i for i, sc in s_base.items() if sc >= 0.35]
        cand_ids.sort(key=lambda i: max(s_base[i], 0.85 * s_contra.get(i, 0.0)), reverse=True)

        accepted_idx: list[int] = []
        accepted_bm25: list[float] = []
        seen_groups: set[str] = set()
        seen_families_hash: set[tuple[str, str]] = set()
        for i in cand_ids:
            p = raw_passages[i]
            pub_dt = pub_dts[i]
            if cutoff is not None and pub_dt is not None and pub_dt > cutoff:
                continue
            if is_leak[i]:
                continue
            fam = str(p.get("source_family") or "unknown")
            dup_key = str(p.get("duplicate_group") or p["passage_id"])
            norm_head = " ".join(p["text"].lower().split()[:18])
            fam_key = (fam.lower(), norm_head)
            if dup_key in seen_groups or fam_key in seen_families_hash:
                continue
            seen_groups.add(dup_key)
            seen_families_hash.add(fam_key)
            accepted_idx.append(i)
            accepted_bm25.append(max(s_base[i], 0.85 * s_contra.get(i, 0.0)))
            if len(accepted_idx) >= bm25_k:
                break

        if not accepted_idx:
            retrieved: list[dict[str, Any]] = []
        else:
            cos_scores = cosine_similarity(claim_vecs[ci], tfidf_corpus[accepted_idx])[0]
            max_b = max(accepted_bm25) or 1.0
            reranked = []
            for idx_p, bm_s, cos_s in zip(accepted_idx, accepted_bm25, cos_scores):
                hs = 0.65 * (bm_s / max_b) + 0.35 * float(cos_s)
                reranked.append((hs, idx_p))
            reranked.sort(key=lambda x: x[0], reverse=True)
            retrieved = [
                {
                    "passage_id": raw_passages[idx_p]["passage_id"],
                    "text": raw_passages[idx_p]["text"],
                    "retrieval_score": round(float(hs), 4),
                    "source_family": raw_passages[idx_p].get("source_family"),
                    "published_at": raw_passages[idx_p].get("published_at"),
                }
                for hs, idx_p in reranked[:top_k]
            ]

        out_lines.append(json.dumps({"id": rec["id"], "retrieved": retrieved}))
        gold = set(rec.get("gold_evidence_ids") or [])
        if gold:
            hit = int(bool(gold & {x["passage_id"] for x in retrieved}))
            recall_hits[rec["split"]].append(hit)

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_cache_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    summary = {sp: round(sum(v) / max(1, len(v)), 4) for sp, v in recall_hits.items()}
    return {"elapsed_sec": round(time.perf_counter() - t0, 2), "recall": summary}


if __name__ == "__main__":
    p_dir = Path("product/datasets/news/processed")
    stats = build_hybrid_cache(
        p_dir / "corpus.jsonl",
        p_dir / "claims.jsonl",
        p_dir / "hybrid_top5.jsonl",
    )
    print(json.dumps(stats, indent=2))
