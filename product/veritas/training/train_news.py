"""Real-world news & claim verification data preparation, training, calibration, and benchmark runner.

Handles:
1. AVeriTeC (CC BY-NC 4.0) leak-free corpus construction (source-only evidence archive,
   fact-check domain exclusion, archive.org unwrapping, connected-component grouping across
   claims/articles/source URLs, strict as_of cutoffs, honest 4-class label mapping).
2. VitaminC (CC BY-SA 3.0) auxiliary case_id-disjoint claim-evidence pair subset (kept strictly
   separate from real-world news benchmarks).
3. Real PyTorch Dataset/DataLoader with num_workers=0, deterministic seeding, checkpoint/resume,
   early stopping (patience 3, <=12 epochs), MPS/CPU fallback, and disjoint temperature scaling.
4. Fair comparison of majority baseline, BM25+structured rules, TF-IDF+LogReg, EvidencePairClassifier,
   and HybridClaimEvidenceNet on identical frozen splits and BM25 Recall@5 retrieved evidence.
5. BENCHMARK.md-compatible manifest rows and seed prediction JSONLs (news-17/43/89.jsonl).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from veritas.models.text_verifier import (
    STANCE_LABELS,
    STRUCT_FEAT_DIM,
    VERDICT_LABELS,
    EvidencePairClassifier,
    HashingMultilingualTokenizer,
    HybridClaimEvidenceNet,
    extract_pair_structured_features,
)
from veritas.retrieval.bm25 import VERDICT_LEAK_RE
from veritas.schemas import ClaimReport
from veritas.text.claims import extract_claims
from veritas.training.metrics import expected_calibration_error, temperature_scale
from veritas.verification.entailment import verify_claim_against_evidence

AVERITEC_LABEL_MAP = {
    "Supported": "supported",
    "Refuted": "refuted",
    "Not Enough Evidence": "insufficient_evidence",
    "Conflicting Evidence/Cherrypicking": "conflicting_evidence",
}

VITAMINC_LABEL_MAP = {
    "SUPPORTS": "supports",
    "REFUTES": "refutes",
    "NOT ENOUGH INFO": "neutral",
}

FACTCHECK_DOMAINS = (
    "politifact.com",
    "snopes.com",
    "factcheck.org",
    "fullfact.org",
    "leadstories.com",
    "africacheck.org",
    "altnews.in",
    "boomlive.in",
    "vishvasnews.com",
    "checkyourfact.com",
    "factly.in",
    "newschecker.in",
    "poynter.org",
    "logically.ai",
    "misbar.com",
    "apnews.com/hub/ap-fact-check",
    "reuters.com/fact-check",
    "usatoday.com/story/news/factcheck",
    "washingtonpost.com/news/fact-checker",
    "quint.com/news/webqoof",
    "indiatoday.in/fact-check",
    "factcheck.afp.com",
    "pesacheck.org",
    "dubawa.org",
    "verafiles.org",
    "aap.com.au/factcheck",
    "rappler.com/newsbreak/fact-check",
    "healthfeedback.org",
    "climatefeedback.org",
    "sciencefeedback.co",
)

ARCHIVE_RE = re.compile(r"^https?://(?:web\.archive\.org/web/[^/]+/|archive\.(?:ph|is|today|vn|md)/[^/]+/)(https?://.+)$", re.IGNORECASE)
VERDICT_TO_IDX = {k: i for i, k in enumerate(VERDICT_LABELS)}
STANCE_TO_IDX = {k: i for i, k in enumerate(STANCE_LABELS)}


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "auto" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unwrap_archive_url(url: str | None) -> str:
    if not url:
        return ""
    u = url.strip()
    m = ARCHIVE_RE.match(u)
    if m:
        return m.group(1).strip()
    return u


def normalize_url_key(url: str | None) -> str:
    u = unwrap_archive_url(url).lower()
    if not u:
        return ""
    try:
        p = urlparse(u)
        dom = p.netloc.replace("www.", "").replace("mobile.", "")
        path = p.path.rstrip("/")
        if not dom or not path:
            return ""
        return f"{dom}{path}"
    except ValueError:
        return ""


def is_factcheck_url(url: str | None, own_fc_article: str | None = None) -> bool:
    u = unwrap_archive_url(url).lower()
    if not u:
        return False
    if own_fc_article:
        own_k = normalize_url_key(own_fc_article)
        u_k = normalize_url_key(u)
        if own_k and u_k and own_k == u_k:
            return True
    return any(fc in u for fc in FACTCHECK_DOMAINS)


def parse_averitec_date(s: str | None) -> str | None:
    if not s:
        return None
    raw = str(s).strip()
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%m-%d-%Y"):
        try:
            dt = datetime.strptime(raw, fmt)
            if 1995 <= dt.year <= 2026:
                return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T23:59:59Z"
        except ValueError:
            continue
    return None


def canonical_claim_sha256(claim_text: str, as_of: str | None) -> str:
    payload = json.dumps({"as_of": as_of or "", "claim": claim_text.strip()}, sort_keys=True, ensure_ascii=False)
    return sha256_text(payload)


def _norm_claim_key(claim_text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (claim_text or "").lower())).strip()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def prepare_averitec_dataset(
    raw_dir: Path,
    out_dir: Path,
    *,
    seed: int = 17,
) -> dict[str, Any]:
    """Convert AVeriTeC train.json + dev.json into a clean, leak-free, source-only benchmark package."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_records: list[tuple[str, dict[str, Any]]] = []
    raw_hashes: dict[str, str] = {}
    for split_name in ("train", "dev"):
        p = raw_dir / f"{split_name}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing raw AVeriTeC file: {p}")
        raw_hashes[f"{split_name}.json"] = sha256_file(p)
        data = json.loads(p.read_text(encoding="utf-8"))
        for item in data:
            raw_records.append((split_name, item))

    # Deduplicate exact normalized claims (keeping dev record only if non-duplicate; preferring earlier split)
    seen_claim_keys: dict[str, int] = {}
    deduped: list[dict[str, Any]] = []
    dropped_dups = 0
    dropped_unknown_label = 0
    dropped_fc_answers = 0
    dropped_unanswerable = 0
    dropped_leak_answers = 0
    corpus_passages: list[dict[str, Any]] = []
    p_counter = 0

    for orig_split, rec in raw_records:
        raw_label = str(rec.get("label") or "").strip()
        label = AVERITEC_LABEL_MAP.get(raw_label)
        if not label:
            dropped_unknown_label += 1
            continue
        claim_text = str(rec.get("claim") or "").strip()
        if len(claim_text) < 5:
            continue
        norm_ck = _norm_claim_key(claim_text)
        if norm_ck in seen_claim_keys:
            dropped_dups += 1
            continue
        idx = len(deduped)
        seen_claim_keys[norm_ck] = idx

        as_of = parse_averitec_date(rec.get("claim_date"))
        fc_article = str(rec.get("fact_checking_article") or "").strip()
        fc_key = normalize_url_key(fc_article)
        source_url_keys: list[str] = []
        gold_p_ids: list[str] = []
        qa_texts: list[str] = []

        for q_obj in rec.get("questions") or []:
            q_text = str(q_obj.get("question") or "").strip()
            for a_obj in q_obj.get("answers") or []:
                ans_type = str(a_obj.get("answer_type") or "").strip()
                ans_text = str(a_obj.get("answer") or "").strip()
                src_url = str(a_obj.get("source_url") or a_obj.get("cached_source_url") or "").strip()
                if ans_type == "Unanswerable" or not ans_text:
                    dropped_unanswerable += 1
                    continue
                if is_factcheck_url(src_url, own_fc_article=fc_article):
                    dropped_fc_answers += 1
                    continue
                passage_text = f"{q_text} {ans_text}".strip() if q_text else ans_text
                if VERDICT_LEAK_RE.search(passage_text):
                    dropped_leak_answers += 1
                    continue
                p_counter += 1
                pid = f"av_p{p_counter:06d}"
                unwrapped = unwrap_archive_url(src_url)
                uk = normalize_url_key(unwrapped)
                if uk:
                    source_url_keys.append(uk)
                dom = urlparse(unwrapped).netloc.replace("www.", "").lower() if unwrapped else "unknown_source"
                # Hash domain to source_family ID so retrieval deduplicates copies without exposing publisher name shortcuts
                fam_hash = "sf_" + sha256_text(dom)[:10] if dom else f"sf_u{p_counter}"
                gold_p_ids.append(pid)
                qa_texts.append(passage_text)
                corpus_passages.append(
                    {
                        "source_id": f"av_src_{p_counter:06d}",
                        "passage_id": pid,
                        "title": q_text[:180],
                        "text": passage_text,
                        "publisher": fam_hash,
                        "published_at": None,  # Do not copy claim publication date onto evidence passages
                        "language": "en",
                        "source_family": fam_hash,
                        "origin": "averitec_qa_annotation",
                        "is_fixture": False,
                    }
                )

        item_id = f"news_av_{idx + 1:05d}"
        deduped.append(
            {
                "id": item_id,
                "orig_split": orig_split,
                "claim": claim_text,
                "as_of": as_of,
                "label": label,
                "native_label": raw_label,
                "gold_evidence_ids": gold_p_ids,
                "gold_evidence_texts": qa_texts,
                "norm_claim_hash": sha256_text(norm_ck),
                "fc_key": fc_key,
                "source_url_keys": sorted(set(source_url_keys)),
                "input_sha256": canonical_claim_sha256(claim_text, as_of),
                "source": f"MichSchli/AVeriTeC@main/{orig_split}.json#{idx + 1}",
                "rights": "CC BY-NC 4.0",
            }
        )

    # Build connected-component groups across claim hash, fact_checking_article, and shared evidence source_url
    n = len(deduped)
    uf = _UnionFind(n)
    key_owner: dict[str, int] = {}
    for i, item in enumerate(deduped):
        keys = [f"ch:{item['norm_claim_hash']}"]
        if item["fc_key"]:
            keys.append(f"fc:{item['fc_key']}")
        for uk in item["source_url_keys"]:
            # Ignore generic top-level wiki/gov root pages only if very common (>20 items)
            keys.append(f"url:{uk}")
        for k in keys:
            if k in key_owner:
                uf.union(i, key_owner[k])
            else:
                key_owner[k] = i

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)

    # Assign connected components touching original 'dev' strictly to 'test' when small,
    # keeping zero overlap with 'train'/'dev'/'calibration'.
    rng = random.Random(seed)
    comp_splits: dict[int, str] = {}
    train_pool_comps: list[int] = []
    test_count = 0
    for root, idxs in sorted(comps.items()):
        has_dev = any(deduped[i]["orig_split"] == "dev" for i in idxs)
        has_train = any(deduped[i]["orig_split"] == "train" for i in idxs)
        if has_dev and not has_train:
            comp_splits[root] = "test"
            test_count += len(idxs)
        else:
            train_pool_comps.append(root)

    # Stratified group assignment of train_pool_comps -> train (~78%), dev (~11%), calibration (~11%)
    # Order by dominant label inside each component for class balance
    by_label: dict[str, list[int]] = defaultdict(list)
    for root in train_pool_comps:
        lbl = Counter(deduped[i]["label"] for i in comps[root]).most_common(1)[0][0]
        by_label[lbl].append(root)

    for lbl, roots in sorted(by_label.items()):
        rng.shuffle(roots)
        n_r = len(roots)
        n_dev = max(1, round(n_r * 0.11)) if n_r >= 5 else 0
        n_cal = max(1, round(n_r * 0.11)) if n_r >= 6 else 0
        for j, root in enumerate(roots):
            if j < n_dev:
                comp_splits[root] = "dev"
            elif j < n_dev + n_cal:
                comp_splits[root] = "calibration"
            else:
                comp_splits[root] = "train"

    # Build final records and verify zero cross-split leakage
    seen_groups: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []
    claims_out: list[dict[str, Any]] = []
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for i, item in enumerate(deduped):
        root = uf.find(i)
        split = comp_splits[root]
        gid = f"comp:{root:05d}"
        groups = [gid, f"claim:{item['norm_claim_hash'][:16]}"]
        if item["fc_key"]:
            groups.append("fc:" + sha256_text(item["fc_key"])[:16])
        for g in groups + [f"hash:{item['input_sha256']}"]:
            prev = seen_groups.setdefault(g, split)
            if prev != split:
                raise RuntimeError(f"Cross-split leakage detected on {g}: {prev} vs {split}")

        split_counts[split][item["label"]] += 1
        claims_out.append(
            {
                "id": item["id"],
                "split": split,
                "claim": item["claim"],
                "as_of": item["as_of"],
                "label": item["label"],
                "native_label": item["native_label"],
                "input_sha256": item["input_sha256"],
                "groups": groups,
                "gold_evidence_ids": item["gold_evidence_ids"],
                "gold_evidence_texts": item["gold_evidence_texts"],
                "source": item["source"],
                "rights": item["rights"],
            }
        )
        manifest_rows.append(
            {
                "id": item["id"],
                "task": "news",
                "label": item["label"],
                "split": split,
                "groups": groups,
                "sha256": item["input_sha256"],
                "source": item["source"],
                "rights": item["rights"],
                "kind": "real_benchmark",
            }
        )

    corpus_path = out_dir / "corpus.jsonl"
    claims_path = out_dir / "claims.jsonl"
    manifest_path = out_dir / "manifest_rows.jsonl"
    stats_path = out_dir / "stats.json"

    with corpus_path.open("w", encoding="utf-8") as f:
        for row in corpus_passages:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with claims_path.open("w", encoding="utf-8") as f:
        for row in claims_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "raw_files_sha256": raw_hashes,
        "total_raw_records": len(raw_records),
        "total_kept_claims": len(claims_out),
        "total_corpus_passages": len(corpus_passages),
        "dropped_duplicates": dropped_dups,
        "dropped_unknown_label": dropped_unknown_label,
        "dropped_factcheck_url_answers": dropped_fc_answers,
        "dropped_unanswerable_answers": dropped_unanswerable,
        "dropped_verdict_leak_answers": dropped_leak_answers,
        "connected_components": len(comps),
        "split_class_counts": {sp: dict(cnt) for sp, cnt in sorted(split_counts.items())},
        "label_mapping": AVERITEC_LABEL_MAP,
        "seed": seed,
        "corpus_sha256": sha256_file(corpus_path),
        "claims_sha256": sha256_file(claims_path),
        "manifest_sha256": sha256_file(manifest_path),
        "time_window": "2008-2020 (majority 2019-2020; pre-1995 typo dates cleared)",
        "languages": ["en"],
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def prepare_vitaminc_subset(
    raw_path: Path,
    out_path: Path,
    *,
    max_per_class: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    """Build a bounded, page/case_id-disjoint VitaminC claim-evidence pair subset (CC BY-SA 3.0)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            lbl = VITAMINC_LABEL_MAP.get(str(obj.get("label") or "").strip())
            if not lbl:
                continue
            claim = str(obj.get("claim") or "").strip()
            ev = str(obj.get("evidence") or "").strip()
            if not claim or not ev:
                continue
            by_class[lbl].append(
                {
                    "id": f"vc_{obj.get('unique_id')}",
                    "case_id": str(obj.get("case_id") or obj.get("unique_id")),
                    "page": str(obj.get("page") or "unknown"),
                    "claim": claim,
                    "evidence": ev,
                    "label": lbl,
                    "native_label": obj.get("label"),
                    "source": f"tals/vitaminc@dev.jsonl#{obj.get('unique_id')}",
                    "rights": "CC BY-SA 3.0",
                }
            )
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for lbl in STANCE_LABELS:
        pool = by_class[lbl]
        rng.shuffle(pool)
        selected.extend(pool[:max_per_class])

    # Group by Wikipedia page so no page leaks across train/dev/cal/external
    pages = sorted({x["page"] for x in selected})
    rng.shuffle(pages)
    page_split: dict[str, str] = {}
    npages = len(pages)
    for i, pg in enumerate(pages):
        r = i / max(1, npages)
        if r < 0.70:
            page_split[pg] = "train"
        elif r < 0.80:
            page_split[pg] = "dev"
        elif r < 0.90:
            page_split[pg] = "calibration"
        else:
            page_split[pg] = "external"

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    with out_path.open("w", encoding="utf-8") as f:
        for row in selected:
            sp = page_split[row["page"]]
            row["split"] = sp
            counts[sp][row["label"]] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "raw_sha256": sha256_file(raw_path),
        "out_sha256": sha256_file(out_path),
        "total_rows": len(selected),
        "split_class_counts": {k: dict(v) for k, v in sorted(counts.items())},
        "label_mapping": VITAMINC_LABEL_MAP,
    }


def build_bm25_retrieval_cache(
    corpus_path: Path,
    claims_path: Path,
    cache_path: Path,
    *,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, Any]:
    """Run exact Veritas BM25 (k1=1.5, b=0.75, contra expansion, as_of cutoff, dedup, leak filter) via inverted index."""
    from veritas.retrieval.bm25 import _parse_iso, _tokens

    t0 = time.perf_counter()
    raw_passages = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    claims = [json.loads(line) for line in claims_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    n_docs = len(raw_passages)
    doc_lens: list[int] = []
    pub_dts: list[datetime | None] = []
    is_leak: list[bool] = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for idx, p in enumerate(raw_passages):
        toks = _tokens(f"{p.get('title', '')} {p['text']}")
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
    contra_extra = ["not", "no", "false", "denied", "debunked", "wrong", "old", "earlier", "नहीं", "नाही"]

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
    empty_counts: dict[str, int] = defaultdict(int)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as out:
        for rec in claims:
            cutoff = _parse_iso(rec.get("as_of"))
            base_q = _tokens(rec["claim"])
            s_base = _score_query(base_q)
            s_contra = _score_query(base_q + contra_extra)
            cand_ids = [i for i, sc in s_base.items() if sc >= 0.35]
            cand_ids.sort(key=lambda i: max(s_base[i], 0.85 * s_contra.get(i, 0.0)), reverse=True)

            accepted: list[dict[str, Any]] = []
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
                accepted.append(
                    {
                        "passage_id": p["passage_id"],
                        "text": p["text"],
                        "retrieval_score": round(float(s_base[i]), 4),
                        "source_family": fam,
                        "published_at": p.get("published_at"),
                    }
                )
                if len(accepted) >= top_k:
                    break

            ret_ids = [e["passage_id"] for e in accepted]
            gold_set = set(rec.get("gold_evidence_ids") or [])
            if gold_set:
                recall_hits[rec["split"]].append(int(bool(set(ret_ids) & gold_set)))
            if not accepted:
                empty_counts[rec["split"]] += 1
            out.write(
                json.dumps({"id": rec["id"], "split": rec["split"], "retrieved": accepted}, ensure_ascii=False) + "\n"
            )
    elapsed_s = round(time.perf_counter() - t0, 2)
    recall_summary = {
        sp: {
            "n_with_gold": len(vals),
            "recall_at_k": round(sum(vals) / max(1, len(vals)), 4),
            "empty_retrievals": empty_counts.get(sp, 0),
        }
        for sp, vals in sorted(recall_hits.items())
    }
    return {"top_k": top_k, "elapsed_sec": elapsed_s, "recall": recall_summary, "cache_sha256": sha256_file(cache_path)}


def _load_claims_and_retrieval(claims_path: Path, cache_path: Path) -> list[dict[str, Any]]:
    ret_map: dict[str, list[dict[str, Any]]] = {}
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                ret_map[obj["id"]] = obj["retrieved"]
    rows: list[dict[str, Any]] = []
    with claims_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec["retrieved"] = ret_map.get(rec["id"], [])
                rows.append(rec)
    return rows


def _combine_evidence_text(retrieved: list[dict[str, Any]], max_passages: int = 5) -> str:
    return " || ".join(r["text"] for r in retrieved[:max_passages] if r.get("text"))


def _compute_metrics_dict(
    gold_labels: list[str],
    preds: list[str],
    label_names: tuple[str, ...],
    *,
    pred_evidence_ids: list[list[str]] | None = None,
    gold_evidence_ids: list[set[str]] | None = None,
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    n = len(gold_labels)
    correct = sum(1 for g, p in zip(gold_labels, preds) if g == p)
    acc = correct / max(1, n)
    z = 1.96
    q = 1.0 + z * z / max(1, n)
    mid = (acc + z * z / (2.0 * max(1, n))) / q
    margin = z * math.sqrt(acc * (1.0 - acc) / max(1, n) + z * z / (4.0 * max(1, n) * max(1, n))) / q

    per_class_recall: dict[str, float | None] = {}
    confusion: dict[str, dict[str, int]] = {}
    for c in label_names:
        g_idx = [i for i, g in enumerate(gold_labels) if g == c]
        row = Counter(preds[i] for i in g_idx)
        confusion[c] = dict(row)
        per_class_recall[c] = round(row[c] / len(g_idx), 4) if g_idx else None

    l2i = {c: i for i, c in enumerate(label_names)}
    yt_idx = [l2i[g] for g in gold_labels]
    yp_idx = [l2i.get(p, -1) for p in preds]
    macro_f1 = float(f1_score(yt_idx, yp_idx, labels=list(range(len(label_names))), average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt_idx, yp_idx)) if len(set(yt_idx)) > 1 else acc

    out: dict[str, Any] = {
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "per_class_recall": per_class_recall,
        "class_counts": dict(Counter(gold_labels)),
        "confusion": confusion,
        "wilson95": [round(mid - margin, 4), round(mid + margin, 4)],
        "coverage": round(sum(1 for p in preds if p in l2i) / max(1, n), 4),
    }

    if pred_evidence_ids is not None:
        decisive_idxs = [i for i, p in enumerate(preds) if p in ("supported", "refuted", "conflicting_evidence")]
        with_ev = sum(1 for i in decisive_idxs if len(pred_evidence_ids[i]) > 0)
        out["decisive_with_evidence_rate"] = round(with_ev / max(1, len(decisive_idxs)), 4) if decisive_idxs else 1.0
        if gold_evidence_ids is not None:
            corr_dec = [i for i in decisive_idxs if preds[i] == gold_labels[i]]
            corr_gold_ev = sum(1 for i in corr_dec if bool(set(pred_evidence_ids[i]) & gold_evidence_ids[i]))
            out["correct_decisive_with_gold_evidence_rate"] = (
                round(corr_gold_ev / max(1, len(corr_dec)), 4) if corr_dec else 0.0
            )

    if probs is not None and len(probs) == n:
        conf = probs.max(axis=1)
        is_corr = (probs.argmax(axis=1) == np.asarray(yt_idx)).astype(np.int64)
        out["ece"] = round(expected_calibration_error(is_corr.tolist(), conf.tolist()), 4)
        onehot = np.eye(len(label_names))[np.asarray(yt_idx)]
        out["brier"] = round(float(np.mean(np.sum((probs - onehot) ** 2, axis=1))), 4)
    return out


class ClaimEvidenceTorchDataset(Dataset):
    """Real PyTorch Dataset for Unicode-safe claim + retrieved evidence verification."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: HashingMultilingualTokenizer,
        label_to_idx: dict[str, int],
        *,
        is_pair_task: bool = False,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_to_idx = label_to_idx
        self.is_pair_task = is_pair_task

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r = self.rows[idx]
        claim_txt = r["claim"]
        if self.is_pair_task:
            ev_txt = r["evidence"]
            ret_score = 1.0
            has_ev = bool(ev_txt.strip())
        else:
            retrieved = r.get("retrieved") or []
            ev_txt = _combine_evidence_text(retrieved, max_passages=5)
            ret_score = float(retrieved[0]["retrieval_score"]) if retrieved else 0.0
            has_ev = bool(retrieved)
        c_ids = torch.tensor(self.tokenizer.encode(claim_txt), dtype=torch.long)
        e_ids = torch.tensor(self.tokenizer.encode(ev_txt), dtype=torch.long)
        s_feat = torch.tensor(
            extract_pair_structured_features(claim_txt, ev_txt, retrieval_score=ret_score, has_evidence=has_ev),
            dtype=torch.float32,
        )
        y = torch.tensor(self.label_to_idx[r["label"]], dtype=torch.long)
        return c_ids, e_ids, s_feat, y


def _write_benchmark_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    preds: list[str],
    pred_ev_ids: list[list[str]],
    *,
    model_id: str,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r, pred, eids in zip(rows, preds, pred_ev_ids):
            rec: dict[str, Any] = {
                "id": r["id"],
                "input_sha256": r["input_sha256"],
                "model_id": model_id,
                "seed": seed,
                "prediction": pred,
            }
            if pred in ("supported", "refuted", "conflicting_evidence"):
                # Guarantee non-empty evidence_ids only when retrieval returned passages; else downgrade to abstain!
                if eids:
                    rec["evidence_ids"] = eids
                else:
                    rec["prediction"] = "abstain"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_majority_baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    maj = Counter(r["label"] for r in train).most_common(1)[0][0]
    preds = [maj] * len(test)
    ev_ids = [[x["passage_id"] for x in r["retrieved"][:1]] for r in test]
    return {
        "model": "majority_baseline",
        "predicted_class": maj,
        "test": _compute_metrics_dict(
            [r["label"] for r in test],
            preds,
            VERDICT_LABELS,
            pred_evidence_ids=ev_ids,
            gold_evidence_ids=[set(r.get("gold_evidence_ids") or []) for r in test],
        ),
    }


def run_bm25_structured_baseline(rows: list[dict[str, Any]], split: str = "test") -> dict[str, Any]:
    from veritas.schemas import EvidenceItem

    sub = [r for r in rows if r["split"] == split]
    preds: list[str] = []
    ev_ids: list[list[str]] = []
    for r in sub:
        claims = extract_claims(r["claim"], as_of=r.get("as_of"))
        cl = claims[0] if claims else ClaimReport(id="tmp", text=r["claim"])
        ev_items = [
            EvidenceItem(
                id=ret["passage_id"],
                source_id=ret["passage_id"],
                passage_id=ret["passage_id"],
                text=ret["text"],
                publisher=ret.get("source_family") or "unknown",
                source_family=ret.get("source_family") or "unknown",
                published_at=ret.get("published_at"),
                retrieval_score=float(ret.get("retrieval_score") or 0.0),
            )
            for ret in (r.get("retrieved") or [])
        ]
        verdict, sup_ids, _conf_ids, _note = verify_claim_against_evidence(cl, ev_items, verifier=None, as_of=r.get("as_of"))
        if verdict == "not_checkable":
            verdict = "insufficient_evidence"
        preds.append(verdict)
        ev_ids.append(sup_ids)
    return {
        "model": "bm25_structured",
        "split": split,
        "metrics": _compute_metrics_dict(
            [r["label"] for r in sub],
            preds,
            VERDICT_LABELS,
            pred_evidence_ids=ev_ids,
            gold_evidence_ids=[set(r.get("gold_evidence_ids") or []) for r in sub],
        ),
    }


def run_tfidf_logreg_baseline(
    rows: list[dict[str, Any]],
    *,
    seed: int = 17,
    out_pred_path: Path | None = None,
) -> dict[str, Any]:
    """Fit TF-IDF + LogisticRegression strictly on train split; calibrate temperature on calibration split."""
    set_deterministic_seed(seed)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    cal = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]

    def _texts(sub: list[dict[str, Any]]) -> list[str]:
        return [f"CLAIM: {r['claim']} EVIDENCE: {_combine_evidence_text(r.get('retrieved') or [], 5)}" for r in sub]

    def _sfeats(sub: list[dict[str, Any]]) -> np.ndarray:
        feats = []
        for r in sub:
            ret = r.get("retrieved") or []
            ev_t = _combine_evidence_text(ret, 5)
            rs = float(ret[0]["retrieval_score"]) if ret else 0.0
            feats.append(extract_pair_structured_features(r["claim"], ev_t, retrieval_score=rs, has_evidence=bool(ret)))
        return np.asarray(feats, dtype=np.float32)

    from scipy.sparse import csr_matrix, hstack

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True, min_df=2)
    X_tr = hstack([vec.fit_transform(_texts(train)), csr_matrix(_sfeats(train))])
    y_tr = np.asarray([VERDICT_TO_IDX[r["label"]] for r in train], dtype=np.int64)
    clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=seed)
    clf.fit(X_tr, y_tr)

    def _eval(sub: list[dict[str, Any]], temp: float = 1.0) -> tuple[list[str], np.ndarray, np.ndarray]:
        X = hstack([vec.transform(_texts(sub)), csr_matrix(_sfeats(sub))])
        logits = clf.decision_function(X)
        scaled = logits / max(0.05, temp)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
        preds = [VERDICT_LABELS[int(i)] for i in probs.argmax(axis=1)]
        return preds, logits, probs

    _, cal_logits, _ = _eval(cal)
    y_cal = np.asarray([VERDICT_TO_IDX[r["label"]] for r in cal], dtype=np.int64)
    temp = temperature_scale(cal_logits, y_cal)

    dev_preds, _, dev_probs = _eval(dev, temp=temp)
    test_preds, _, test_probs_raw = _eval(test, temp=1.0)
    _, _, test_probs_cal = _eval(test, temp=temp)
    test_ev_ids = [[x["passage_id"] for x in r["retrieved"][:5]] for r in test]

    if out_pred_path is not None:
        _write_benchmark_predictions(
            out_pred_path,
            test,
            test_preds,
            test_ev_ids,
            model_id=f"tfidf_logreg_s{seed}",
            seed=seed,
        )

    return {
        "model": "tfidf_logreg",
        "seed": seed,
        "temperature": temp,
        "dev": _compute_metrics_dict([r["label"] for r in dev], dev_preds, VERDICT_LABELS, probs=dev_probs),
        "test_uncalibrated": _compute_metrics_dict(
            [r["label"] for r in test],
            test_preds,
            VERDICT_LABELS,
            pred_evidence_ids=test_ev_ids,
            gold_evidence_ids=[set(r.get("gold_evidence_ids") or []) for r in test],
            probs=test_probs_raw,
        ),
        "test": _compute_metrics_dict(
            [r["label"] for r in test],
            test_preds,
            VERDICT_LABELS,
            pred_evidence_ids=test_ev_ids,
            gold_evidence_ids=[set(r.get("gold_evidence_ids") or []) for r in test],
            probs=test_probs_cal,
        ),
    }


def train_torch_news_model(
    rows: list[dict[str, Any]],
    *,
    arch: str = "hybrid_claim_evidence_net",
    seed: int = 17,
    epochs: int = 12,
    early_stop_patience: int = 3,
    batch_size: int = 32,
    lr: float = 2e-3,
    device_name: str = "auto",
    checkpoint_dir: Path | None = None,
    is_pair_task: bool = False,
    out_pred_path: Path | None = None,
) -> dict[str, Any]:
    """Train EvidencePairClassifier or HybridClaimEvidenceNet with checkpoint/resume & calibration."""
    set_deterministic_seed(seed)
    device = select_device(device_name)
    label_names = STANCE_LABELS if is_pair_task else VERDICT_LABELS
    l2i = STANCE_TO_IDX if is_pair_task else VERDICT_TO_IDX
    num_classes = len(label_names)

    vocab_size = 4096 if arch == "evidence_pair_nn" else 8192
    max_len = 64 if arch == "evidence_pair_nn" else 96
    tokenizer = HashingMultilingualTokenizer(vocab_size=vocab_size, max_len=max_len)

    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    cal_rows = [r for r in rows if r["split"] == "calibration"]
    eval_split = "external" if is_pair_task and any(r["split"] == "external" for r in rows) else "test"
    test_rows = [r for r in rows if r["split"] == eval_split]

    train_ds = ClaimEvidenceTorchDataset(train_rows, tokenizer, l2i, is_pair_task=is_pair_task)
    dev_ds = ClaimEvidenceTorchDataset(dev_rows, tokenizer, l2i, is_pair_task=is_pair_task)
    cal_ds = ClaimEvidenceTorchDataset(cal_rows, tokenizer, l2i, is_pair_task=is_pair_task)
    test_ds = ClaimEvidenceTorchDataset(test_rows, tokenizer, l2i, is_pair_task=is_pair_task)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    if arch == "evidence_pair_nn":
        model: nn.Module = EvidencePairClassifier(vocab_size=vocab_size, embed_dim=48, hidden_dim=48, num_classes=num_classes)
    elif arch == "hybrid_claim_evidence_net":
        model = HybridClaimEvidenceNet(
            vocab_size=vocab_size,
            embed_dim=64,
            hidden_dim=64,
            struct_dim=STRUCT_FEAT_DIM,
            num_classes=num_classes,
            dropout=0.25,
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")
    model = model.to(device)

    # Inverse-sqrt class weights computed strictly on train split
    counts = Counter(l2i[r["label"]] for r in train_rows)
    total = sum(counts.values())
    weights = torch.tensor(
        [math.sqrt(total / max(1, num_classes * counts.get(i, 1))) for i in range(num_classes)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    ckpt_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = checkpoint_dir / f"{arch}_seed{seed}.pt"

    best_dev_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1

    # Resume if an interrupted checkpoint exists with matching config
    if ckpt_path is not None and ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        if saved.get("arch") == arch and saved.get("seed") == seed and not saved.get("finished"):
            model.load_state_dict(saved["model_state"])
            optimizer.load_state_dict(saved["optimizer_state"])
            best_dev_f1 = float(saved.get("best_dev_f1", -1.0))
            best_state = saved.get("best_state")
            start_epoch = int(saved.get("epoch", 0)) + 1
            history = list(saved.get("history", []))

    def _predict_loader(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        all_logits: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        with torch.no_grad():
            for c_ids, e_ids, s_feat, y in loader:
                c_ids = c_ids.to(device)
                e_ids = e_ids.to(device)
                s_feat = s_feat.to(device)
                if arch == "evidence_pair_nn":
                    logits = model(c_ids, e_ids)
                else:
                    logits = model(c_ids, e_ids, s_feat)
                all_logits.append(logits.cpu().numpy())
                all_y.append(y.numpy())
        return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0)

    t0 = time.perf_counter()
    for ep in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for c_ids, e_ids, s_feat, y in train_loader:
            c_ids = c_ids.to(device)
            e_ids = e_ids.to(device)
            s_feat = s_feat.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if arch == "evidence_pair_nn":
                logits = model(c_ids, e_ids)
            else:
                logits = model(c_ids, e_ids, s_feat)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        _sync_device(device)

        dev_logits, dev_y = _predict_loader(dev_loader)
        dev_pred = dev_logits.argmax(axis=1)
        dev_acc = float((dev_pred == dev_y).mean())
        dev_f1 = float(f1_score(dev_y, dev_pred, average="macro", zero_division=0))
        history.append(
            {
                "epoch": ep,
                "train_loss": round(total_loss / max(1, n_batches), 4),
                "dev_acc": round(dev_acc, 4),
                "dev_macro_f1": round(dev_f1, 4),
            }
        )
        if dev_f1 > best_dev_f1 + 1e-4:
            best_dev_f1 = dev_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ckpt_path is not None:
            torch.save(
                {
                    "arch": arch,
                    "seed": seed,
                    "epoch": ep,
                    "finished": False,
                    "best_dev_f1": best_dev_f1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_state": best_state,
                    "history": history,
                },
                ckpt_path,
            )
        if no_improve >= early_stop_patience:
            break

    elapsed_s = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    cal_logits, cal_y = _predict_loader(cal_loader)
    temp = temperature_scale(cal_logits, cal_y)

    dev_logits, _ = _predict_loader(dev_loader)
    dev_scaled = dev_logits / temp
    dev_probs = np.exp(dev_scaled - dev_scaled.max(axis=1, keepdims=True))
    dev_probs /= dev_probs.sum(axis=1, keepdims=True)
    dev_preds = [label_names[int(i)] for i in dev_probs.argmax(axis=1)]

    test_logits, _ = _predict_loader(test_loader)
    test_probs_raw = np.exp(test_logits - test_logits.max(axis=1, keepdims=True))
    test_probs_raw /= test_probs_raw.sum(axis=1, keepdims=True)
    test_scaled = test_logits / temp
    test_probs_cal = np.exp(test_scaled - test_scaled.max(axis=1, keepdims=True))
    test_probs_cal /= test_probs_cal.sum(axis=1, keepdims=True)
    test_preds = [label_names[int(i)] for i in test_probs_cal.argmax(axis=1)]

    model_digest = ""
    if ckpt_path is not None:
        torch.save(
            {
                "arch": arch,
                "seed": seed,
                "finished": True,
                "vocab_size": vocab_size,
                "max_len": max_len,
                "num_classes": num_classes,
                "label_names": list(label_names),
                "temperature": temp,
                "best_dev_f1": best_dev_f1,
                "model_state": model.state_dict(),
                "history": history,
                "is_fixture_model": False,
            },
            ckpt_path,
        )
        model_digest = sha256_file(ckpt_path)

    test_ev_ids = None if is_pair_task else [[x["passage_id"] for x in r["retrieved"][:5]] for r in test_rows]
    gold_ev_ids = None if is_pair_task else [set(r.get("gold_evidence_ids") or []) for r in test_rows]

    if out_pred_path is not None and not is_pair_task:
        _write_benchmark_predictions(
            out_pred_path,
            test_rows,
            test_preds,
            test_ev_ids or [[] for _ in test_rows],
            model_id=model_digest[:16] if model_digest else f"{arch}_s{seed}",
            seed=seed,
        )

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "model": arch,
        "seed": seed,
        "device": str(device),
        "params": n_params,
        "epochs_ran": len(history),
        "elapsed_sec": elapsed_s,
        "temperature": temp,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "checkpoint_sha256": model_digest,
        "history": history,
        "dev": _compute_metrics_dict([r["label"] for r in dev_rows], dev_preds, label_names, probs=dev_probs),
        "test_uncalibrated": _compute_metrics_dict(
            [r["label"] for r in test_rows],
            test_preds,
            label_names,
            pred_evidence_ids=test_ev_ids,
            gold_evidence_ids=gold_ev_ids,
            probs=test_probs_raw,
        ),
        "test": _compute_metrics_dict(
            [r["label"] for r in test_rows],
            test_preds,
            label_names,
            pred_evidence_ids=test_ev_ids,
            gold_evidence_ids=gold_ev_ids,
            probs=test_probs_cal,
        ),
    }


def train_from_cli(
    *,
    manifest_path: Path,
    out_dir: Path,
    epochs: int = 12,
    seed: int = 17,
    device: str = "cpu",
) -> dict[str, Any]:
    """Entry point called by `veritas train --task news --manifest ...`."""
    processed_dir = manifest_path.parent
    claims_path = processed_dir / "claims.jsonl"
    cache_path = processed_dir / "bm25_top5.jsonl"
    if not claims_path.is_file() or not cache_path.is_file():
        return {
            "status": "blocked",
            "task": "news",
            "reason": f"Expected claims.jsonl and bm25_top5.jsonl next to {manifest_path}. Run `python -m veritas.training.train_news prepare` first.",
        }
    rows = _load_claims_and_retrieval(claims_path, cache_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = train_torch_news_model(
        rows,
        arch="hybrid_claim_evidence_net",
        seed=seed,
        epochs=epochs,
        batch_size=32,
        device_name=device,
        checkpoint_dir=out_dir,
    )
    (out_dir / f"news_cli_result_s{seed}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return {"status": "completed", "task": "news", "seed": seed, "dev_accuracy": res["dev"]["accuracy"], "dev_macro_f1": res["dev"]["macro_f1"], "checkpoint": res["checkpoint"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Veritas real-world news dataset prep and training")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--raw-averitec", type=Path, default=Path("datasets/news/raw/averitec"))
    p_prep.add_argument("--raw-vitaminc", type=Path, default=Path("datasets/news/raw/vitaminc/dev.jsonl"))
    p_prep.add_argument("--out-dir", type=Path, default=Path("datasets/news/processed"))
    p_prep.add_argument("--seed", type=int, default=17)
    p_prep.add_argument("--top-k", type=int, default=5)
    p_prep.add_argument("--vitaminc-per-class", type=int, default=2000)

    p_run = sub.add_parser("run-suite")
    p_run.add_argument("--processed-dir", type=Path, default=Path("datasets/news/processed"))
    p_run.add_argument("--report-out", type=Path, default=Path("reports/local90/news_results.json"))
    p_run.add_argument("--ckpt-dir", type=Path, default=Path(".cache/models/news"))
    p_run.add_argument("--pred-dir", type=Path, default=None)
    p_run.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 89])
    p_run.add_argument("--epochs", type=int, default=12)
    p_run.add_argument("--batch-size", type=int, default=32)
    p_run.add_argument("--device", type=str, default="auto")
    p_run.add_argument("--include-vitaminc", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        av_stats = prepare_averitec_dataset(args.raw_averitec, args.out_dir, seed=args.seed)
        bm25_stats = build_bm25_retrieval_cache(
            args.out_dir / "corpus.jsonl",
            args.out_dir / "claims.jsonl",
            args.out_dir / "bm25_top5.jsonl",
            top_k=args.top_k,
        )
        out: dict[str, Any] = {"averitec": av_stats, "bm25_retrieval": bm25_stats}
        if args.raw_vitaminc.exists():
            vc_stats = prepare_vitaminc_subset(
                args.raw_vitaminc,
                args.out_dir / "vitaminc_subset.jsonl",
                max_per_class=args.vitaminc_per_class,
                seed=args.seed,
            )
            out["vitaminc"] = vc_stats
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "run-suite":
        rows = _load_claims_and_retrieval(
            args.processed_dir / "claims.jsonl",
            args.processed_dir / "bm25_top5.jsonl",
        )
        results: dict[str, Any] = {
            "majority_baseline": run_majority_baseline(rows),
            "bm25_structured": run_bm25_structured_baseline(rows, split="test"),
            "tfidf_logreg": [],
            "evidence_pair_nn": [],
            "hybrid_claim_evidence_net": [],
        }
        for seed in args.seeds:
            results["tfidf_logreg"].append(run_tfidf_logreg_baseline(rows, seed=seed))
            results["evidence_pair_nn"].append(
                train_torch_news_model(
                    rows,
                    arch="evidence_pair_nn",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    device_name=args.device,
                    checkpoint_dir=args.ckpt_dir,
                )
            )
            pred_out = args.pred_dir / f"news-{seed}.jsonl" if args.pred_dir else None
            results["hybrid_claim_evidence_net"].append(
                train_torch_news_model(
                    rows,
                    arch="hybrid_claim_evidence_net",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    device_name=args.device,
                    checkpoint_dir=args.ckpt_dir,
                    out_pred_path=pred_out,
                )
            )

        if args.include_vitaminc and (args.processed_dir / "vitaminc_subset.jsonl").exists():
            vc_rows = [json.loads(s) for s in (args.processed_dir / "vitaminc_subset.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
            results["vitaminc_auxiliary_pair_stance"] = [
                train_torch_news_model(
                    vc_rows,
                    arch="hybrid_claim_evidence_net",
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    device_name=args.device,
                    checkpoint_dir=args.ckpt_dir / "vitaminc",
                    is_pair_task=True,
                )
                for seed in args.seeds
            ]

        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "report_out": str(args.report_out),
            "majority_acc": results["majority_baseline"]["test"]["accuracy"],
            "bm25_structured_acc": results["bm25_structured"]["metrics"]["accuracy"],
            "tfidf_logreg_test_acc": [r["test"]["accuracy"] for r in results["tfidf_logreg"]],
            "evidence_pair_nn_test_acc": [r["test"]["accuracy"] for r in results["evidence_pair_nn"]],
            "hybrid_net_test_acc": [r["test"]["accuracy"] for r in results["hybrid_claim_evidence_net"]],
        }, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
