"""Original compact tokenizer/encoder + evidence-pair classifier for text entailment (CPU-fast, multilingual-safe)."""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from veritas.contracts import EntailmentOutput
from veritas.text.normalize import tokenize_multilingual

STANCE_LABELS = ("supports", "refutes", "neutral")
VERDICT_LABELS = ("supported", "refuted", "insufficient_evidence", "conflicting_evidence")
STRUCT_FEAT_DIM = 14


def extract_pair_structured_features(
    claim_text: str,
    evidence_text: str,
    *,
    retrieval_score: float = 0.0,
    has_evidence: bool = True,
) -> list[float]:
    """Extract leak-free lexical/structural claim-evidence features (no publisher, URL, or verdict signals)."""
    if not has_evidence or not evidence_text.strip():
        return [0.0] * STRUCT_FEAT_DIM
    from veritas.text.normalize import extract_structured_entities

    c_toks = tokenize_multilingual(claim_text)
    e_toks = tokenize_multilingual(evidence_text)
    c_set = {t for t in c_toks if len(t) >= 2}
    e_set = {t for t in e_toks if len(t) >= 2}
    inter = len(c_set & e_set)
    union = len(c_set | e_set)
    c_cov = inter / max(1, len(c_set))
    e_cov = inter / max(1, len(e_set))
    jaccard = inter / max(1, union)
    len_ratio = min(5.0, len(e_toks) / max(1, len(c_toks))) / 5.0

    c_ent = extract_structured_entities(claim_text, as_of=None)
    e_ent = extract_structured_entities(evidence_text, as_of=None)
    c_neg = float(bool(c_ent.get("negated")))
    e_neg = float(bool(e_ent.get("negated")))
    neg_mismatch = float(c_neg != e_neg)

    c_locs = set(c_ent.get("locations") or [])
    e_locs = set(e_ent.get("locations") or [])
    loc_match = float(bool(c_locs and e_locs and (c_locs & e_locs)))
    loc_mismatch = float(bool(c_locs and e_locs and not (c_locs & e_locs)))

    c_nums = {round(float(q["value"]), 3) for q in (c_ent.get("quantities") or [])}
    e_nums = {round(float(q["value"]), 3) for q in (e_ent.get("quantities") or [])}
    num_match = float(bool(c_nums and e_nums and (c_nums & e_nums)))
    num_mismatch = float(bool(c_nums and e_nums and not (c_nums & e_nums)))

    # Explicit answer polarity words often found in extractive/boolean Q&A evidence
    e_low = evidence_text.strip().lower()
    has_yes = float(e_low.startswith("yes") or " yes," in e_low or " yes." in e_low)
    has_no = float(e_low.startswith("no") or " no," in e_low or " no." in e_low)

    return [
        float(c_cov),
        float(e_cov),
        float(jaccard),
        float(len_ratio),
        float(math.tanh(max(0.0, retrieval_score) / 10.0)),
        c_neg,
        e_neg,
        neg_mismatch,
        loc_match,
        loc_mismatch,
        num_match,
        num_mismatch,
        has_yes,
        has_no,
    ]


class HashingMultilingualTokenizer:
    """Deterministic subword + word hashing tokenizer supporting Latin and Devanagari Unicode."""

    def __init__(self, vocab_size: int = 4096, max_len: int = 64) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len

    def _bucket(self, token: str) -> int:
        h = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        return 1 + (int.from_bytes(h, "little") % (self.vocab_size - 1))

    def encode(self, text: str) -> list[int]:
        tokens = tokenize_multilingual(text)
        ids: list[int] = []
        for tok in tokens:
            ids.append(self._bucket(tok))
            if len(tok) >= 4:
                ids.append(self._bucket(tok[:3]))
                ids.append(self._bucket(tok[-3:]))
            if len(ids) >= self.max_len:
                break
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids.extend([0] * (self.max_len - len(ids)))
        return ids


class EvidencePairClassifier(nn.Module):
    """Original Siamese embedding encoder + pair-interaction classifier (supports / refutes / neutral)."""

    def __init__(self, vocab_size: int = 4096, embed_dim: int = 48, hidden_dim: int = 48, num_classes: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        # [c, e, |c-e|, c*e] -> classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(48, num_classes),
        )

    def _encode_pool(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1).to(torch.float32)
        emb = self.embed(ids)
        pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)

    def forward(self, claim_ids: torch.Tensor, ev_ids: torch.Tensor) -> torch.Tensor:
        c = self._encode_pool(claim_ids)
        e = self._encode_pool(ev_ids)
        feat = torch.cat([c, e, (c - e).abs(), c * e], dim=-1)
        return self.classifier(feat)


class HybridClaimEvidenceNet(nn.Module):
    """Compact from-scratch multi-scale Conv + interaction + structured-feature claim-evidence classifier.

    Supports both 3-class stance (supports/refutes/neutral) and 4-class verdict classification.
    Uses shared Unicode-safe hashing embeddings, 1-gram and 3-gram convolutions to capture
    negation phrases, pair interactions [c, e, |c-e|, c*e], and leak-free alignment features.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        struct_dim: int = STRUCT_FEAT_DIM,
        num_classes: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.struct_dim = struct_dim
        self.num_classes = num_classes
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, hidden_dim // 2, kernel_size=1)
        self.conv3 = nn.Conv1d(embed_dim, hidden_dim // 2, kernel_size=3, padding=1)
        self.enc_norm = nn.LayerNorm(hidden_dim)
        self.struct_proj = nn.Sequential(
            nn.LayerNorm(struct_dim),
            nn.Linear(struct_dim, 32),
            nn.GELU(),
        )
        in_dim = hidden_dim * 4 + 32
        self.head = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def _encode(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).to(torch.float32)  # (B, L)
        x = self.embed(ids).transpose(1, 2)  # (B, E, L)
        h1 = torch.relu(self.conv1(x))
        h3 = torch.relu(self.conv3(x))
        h = torch.cat([h1, h3], dim=1)  # (B, H, L)
        mask_c = mask.unsqueeze(1)
        pooled = (h * mask_c).sum(dim=-1) / mask_c.sum(dim=-1).clamp(min=1.0)
        return self.enc_norm(pooled)

    def forward(
        self,
        claim_ids: torch.Tensor,
        ev_ids: torch.Tensor,
        struct_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self._encode(claim_ids)
        e = self._encode(ev_ids)
        if struct_feats is None:
            s_vec = torch.zeros((c.shape[0], 32), dtype=c.dtype, device=c.device)
        else:
            s_vec = self.struct_proj(struct_feats)
        feat = torch.cat([c, e, (c - e).abs(), c * e, s_vec], dim=-1)
        return self.head(feat)


def aggregate_passage_stances(
    stance_probs: Sequence[Sequence[float]] | np.ndarray,
    *,
    source_families: Sequence[str] | None = None,
    support_threshold: float = 0.55,
    refute_threshold: float = 0.55,
    conflict_ratio: float = 0.35,
) -> tuple[str, dict[str, float]]:
    """Aggregate per-passage (supports, refutes, neutral) probabilities into a 4-class Veritas verdict.

    Independent source families vote once (taking max confidence per family). Empty passage lists
    always return 'insufficient_evidence'.
    """
    arr = np.asarray(stance_probs, dtype=np.float64)
    if arr.size == 0 or arr.ndim != 2 or arr.shape[1] != 3:
        return "insufficient_evidence", {"support_score": 0.0, "refute_score": 0.0, "n_families": 0.0}

    if source_families is None or len(source_families) != len(arr):
        fams = [f"fam_{i}" for i in range(len(arr))]
    else:
        fams = [(f or f"fam_{i}").strip().lower() for i, f in enumerate(source_families)]

    fam_best: dict[str, np.ndarray] = {}
    for fam, prob in zip(fams, arr):
        cur = fam_best.get(fam)
        if cur is None or max(prob[0], prob[1]) > max(cur[0], cur[1]):
            fam_best[fam] = prob

    sup_fams = sum(1 for p in fam_best.values() if p[0] >= support_threshold and p[0] > p[1])
    ref_fams = sum(1 for p in fam_best.values() if p[1] >= refute_threshold and p[1] > p[0])
    max_sup = float(max(p[0] for p in fam_best.values()))
    max_ref = float(max(p[1] for p in fam_best.values()))
    summary = {"support_score": round(max_sup, 4), "refute_score": round(max_ref, 4), "n_families": float(len(fam_best))}

    if sup_fams > 0 and ref_fams > 0:
        return "conflicting_evidence", summary
    if max_sup >= support_threshold and max_ref >= refute_threshold and min(max_sup, max_ref) / max(1e-6, max(max_sup, max_ref)) >= conflict_ratio:
        return "conflicting_evidence", summary
    if ref_fams > 0:
        return "refuted", summary
    if sup_fams > 0:
        return "supported", summary
    return "insufficient_evidence", summary


class EvidencePairVerifierAdapter:
    """Wraps a trained EvidencePairClassifier under the Verifier contract."""

    def __init__(
        self,
        model: EvidencePairClassifier,
        tokenizer: HashingMultilingualTokenizer | None = None,
        *,
        name: str = "veritas_evidence_pair_nn",
        revision: str = "0.1.0",
        is_fixture_model: bool = False,
        device: str = "cpu",
        temperature: float = 1.0,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer or HashingMultilingualTokenizer()
        self.name = name
        self.revision = revision
        self.is_fixture_model = is_fixture_model
        self.device = device
        self.temperature = max(0.05, float(temperature))

    @torch.no_grad()
    def verify_pair(self, claim: str, passage: str, language: str = "en") -> EntailmentOutput:
        c_ids = torch.tensor([self.tokenizer.encode(claim)], dtype=torch.long, device=self.device)
        e_ids = torch.tensor([self.tokenizer.encode(passage)], dtype=torch.long, device=self.device)
        logits = self.model(c_ids, e_ids)
        raw_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        cal_probs = torch.softmax(logits / self.temperature, dim=-1)[0].cpu().numpy()
        idx = int(raw_probs.argmax())
        stance = STANCE_LABELS[idx]
        cal_prob = round(float(cal_probs[idx]), 5) if self.temperature != 1.0 else None
        return EntailmentOutput(
            stance=stance,
            raw_score=round(float(raw_probs[idx]), 5),
            calibrated_probability=cal_prob,
            provider=self.name,
            model_revision=self.revision,
            detail=f"EvidencePairClassifier probabilities: supports={raw_probs[0]:.3f}, refutes={raw_probs[1]:.3f}, neutral={raw_probs[2]:.3f}",
        )
