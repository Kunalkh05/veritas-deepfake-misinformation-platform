"""Offline fusion policies with a shared downstream rule, polarity/negation guards, and optional OOF routing.

Canonical comparable policies (all share `_apply_shared_forensic_rule` on fixed evidence):
- evidence_only (default, S43): forensic scores NEVER alter factual event claim verdicts.
- always_available (alias: always_included): admits completed forensic tracks whenever available.
- unresolved_only: admits completed forensic tracks only when evidence_verdict == "insufficient_evidence".
- relevance_only (alias: relevance_gated, N03/N33): admits forensic tracks only when the claim asserts
  media manipulation/authenticity.
- combined: admits forensic tracks only when the claim asserts media manipulation/authenticity AND
  evidence_verdict == "insufficient_evidence", while surfacing context mismatches as review flags
  without letting detectors alone refute news events.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from veritas.schemas import ClaimReport, ClaimVerdict, TrackSignal

Polarity = Literal["asserts_manipulation", "asserts_authentic", "unclear"]

ALL_FUSION_POLICIES: tuple[str, ...] = (
    "evidence_only",
    "always_available",
    "unresolved_only",
    "relevance_only",
    "combined",
)

POLICY_ALIASES: dict[str, str] = {
    "always_included": "always_available",
    "relevance_gated": "relevance_only",
}

VALID_POLICY_NAMES: frozenset[str] = frozenset(ALL_FUSION_POLICIES) | frozenset(POLICY_ALIASES.keys())

# Descriptive-only tracks must never be treated as forensic detector verdicts or trigger quality abstentions.
DESCRIPTIVE_ONLY_TRACKS: frozenset[str] = frozenset({"metadata", "provenance"})

_CLAUSE_BREAK_RE = re.compile(
    r"(?:[,;:.!?।]+|\s+--\s+|\s+—\s+|\s+\b(?:but|however|though|although|while|whereas|yet|and)\b\s+"
    r"|\s+(?:लेकिन|पर|किंतु|परंतु|पण|आणि|और)\s+)",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[^\s,;:.!?।\"'()\[\]{}]+")

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not", "no", "never", "neither", "nor", "without", "hardly", "rarely",
        "cannot", "can't", "cant", "isn't", "isnt", "aren't", "arent",
        "wasn't", "wasnt", "weren't", "werent", "don't", "dont",
        "doesn't", "doesnt", "didn't", "didnt", "won't", "wont",
        "nahi", "nahin", "nah",
        "नहीं", "नही", "नाही", "नाहीं", "नव्हती", "नव्हता", "नव्हते", "नसून", "नसलेला", "नसलेली",
    }
)

_POST_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "nahi", "nahin",
        "नहीं", "नही", "नाही", "नाहीं", "नव्हती", "नव्हता", "नव्हते",
    }
)

# Affirmative idioms containing 'no' that must NOT invert following manipulation/authenticity polarity.
_NO_IDIOM_FOLLOWERS: frozenset[str] = frozenset(
    {"doubt", "question", "wonder", "surprise", "denying", "deny"}
)

_DEV_L = r"(?<![\u0900-\u097F])"
_DEV_R = r"(?![\u0900-\u097F])"

_MANIP_TERM_RE = re.compile(
    r"(?:"
    r"\bai[- ]generated\b|\bgenerated\s+by\s+ai\b|\bai[- ](?:illustration|altered|manipulated|voice|video|image|photo)\b"
    r"|\bai\b"
    r"|\bdeepfakes?\b|\bfake\b|\bsynthetic\b|\bmanipulat(?:ed|ion)\b|\bdoctored\b"
    r"|\bmorphed\b|\bedited\b|\bphotoshopped\b|\bforged\b|\bforgery\b"
    r"|\bface[- ]?swapped\b|\bface[- ]?swap\b|\bvoice[- ]?cloned?\b|\bcloned\s+voice\b|\bcloned\b"
    r"|\bspoof(?:ed|ing)?\b|\bcgi\b|\bfabricated\b|\baltered\b"
    rf"|{_DEV_L}(?:एआई|डीपफेक|फर्जी|छेड़छाड़|संपादित|बनावट|बनावटी|खोटा|खोटी|खोटे|नकली){_DEV_R}"
    r")",
    re.IGNORECASE,
)

_AUTH_TERM_RE = re.compile(
    r"(?:"
    r"\bauthentic\b|\bgenuine\b|\breal\b|\boriginal\b|\bunaltered\b|\bunedited\b"
    r"|\bunmanipulated\b|\bunmodified\b|\bcamera[- ]captured\b|\bbona[- ]?fide\b|\bhuman[- ]speech\b"
    rf"|{_DEV_L}(?:असली|खरा|खरी|खरे|खरोखर){_DEV_R}"
    r")",
    re.IGNORECASE,
)

_ILLUSTRATION_RE = re.compile(r"\billustration\b", re.IGNORECASE)

_ROUTING_FEATURE_NAMES: tuple[str, ...] = (
    "is_manipulation_claim",
    "has_completed_detector",
    "detector_max_score",
    "is_evidence_unresolved",
    "is_context_misleading",
    "detector_inconclusive",
)


@dataclass
class FusionDecision:
    policy_requested: str
    policy_canonical: str
    verdict: ClaimVerdict
    decision_path: list[str] = field(default_factory=list)
    gate_opened: bool = False
    review_flagged: bool = False
    review_reasons: list[str] = field(default_factory=list)


def normalize_policy_name(policy: str | None) -> str:
    """Resolve legacy aliases to canonical policy names; default/unknown -> evidence_only."""
    if not policy:
        return "evidence_only"
    p = str(policy).strip().lower()
    if p in ALL_FUSION_POLICIES:
        return p
    if p in POLICY_ALIASES:
        return POLICY_ALIASES[p]
    return "evidence_only"


def classify_manipulation_polarity(text: str) -> Polarity:
    """Classify whether text asserts manipulation, asserts authenticity, or is unclear.

    Uses strict word boundaries (preventing 'ai' inside 'rain'/'said'/'claim'/'details')
    and local pre-/post-term negation detection for English, Hindi, Marathi, and Hinglish.
    """
    if not text or not text.strip():
        return "unclear"

    votes: set[str] = set()
    for clause in _CLAUSE_BREAK_RE.split(text):
        c = clause.strip()
        if not c:
            continue
        for regex, base_pol, opp_pol in (
            (_MANIP_TERM_RE, "asserts_manipulation", "asserts_authentic"),
            (_AUTH_TERM_RE, "asserts_authentic", "asserts_manipulation"),
        ):
            for m in regex.finditer(c):
                pre_tokens = [t.lower() for t in _TOKEN_RE.findall(c[: m.start()])]
                post_tokens = [t.lower() for t in _TOKEN_RE.findall(c[m.end() :])]
                window = pre_tokens[-5:]
                neg_before = any(
                    tok in _NEGATION_TOKENS
                    and not (tok == "no" and i + 1 < len(window) and window[i + 1] in _NO_IDIOM_FOLLOWERS)
                    for i, tok in enumerate(window)
                )
                neg_after = any(tok in _POST_NEGATION_TOKENS for tok in post_tokens[:2])
                votes.add(opp_pol if (neg_before or neg_after) else base_pol)

    if len(votes) == 1:
        val = next(iter(votes))
        return val  # type: ignore[return-value]
    return "unclear"


def get_completed_forensic_tracks(media_tracks: list[TrackSignal]) -> list[TrackSignal]:
    """Return completed, scored forensic tracks excluding descriptive-only metadata/provenance."""
    return [
        t
        for t in media_tracks
        if t.track not in DESCRIPTIVE_ONLY_TRACKS and t.status == "completed" and t.raw_score is not None
    ]


def _apply_shared_forensic_rule(
    claim: ClaimReport,
    evidence_verdict: ClaimVerdict,
    completed_media: list[TrackSignal],
) -> tuple[ClaimVerdict, list[str]]:
    """Shared downstream decision rule used identically by every policy when its gate opens."""
    if not completed_media:
        return evidence_verdict, ["gate_abstain:no_completed_detector_for_manipulation_claim"]

    if _ILLUSTRATION_RE.search(claim.text) and evidence_verdict == "supported":
        return evidence_verdict, ["disclosed_illustration_does_not_overturn_supported_event"]

    any_manip = any(t.assessment == "manipulation_indicated" for t in completed_media)
    max_score = max((float(t.raw_score or 0.0) for t in completed_media), default=None)
    if any_manip:
        polarity = classify_manipulation_polarity(claim.text)
        if polarity == "asserts_manipulation":
            return "supported", [f"forensic_confirms_manipulation_assertion(max_score={max_score})"]
        if polarity == "asserts_authentic":
            return "refuted", [f"forensic_refutes_authenticity_assertion(max_score={max_score})"]
        if evidence_verdict == "supported":
            return "conflicting_evidence", [f"detector_override_triggered(max_score={max_score})"]
        if evidence_verdict == "insufficient_evidence":
            return "refuted", [f"detector_override_triggered(max_score={max_score})"]
        return evidence_verdict, [f"forensic_signal_noted_no_override(max_score={max_score})"]

    # Check inconclusive status ONLY on evaluated forensic tracks, never descriptive metadata/provenance.
    if any(t.assessment == "inconclusive" for t in completed_media):
        return evidence_verdict, ["gate_abstain:inconclusive_media_quality"]

    return evidence_verdict, ["forensic_no_signal_detected"]


def evaluate_fusion_decision(
    policy: str,
    claim: ClaimReport,
    evidence_verdict: ClaimVerdict,
    media_tracks: list[TrackSignal],
    context_status: str,
) -> FusionDecision:
    """Evaluate one policy decision with full gate/review metadata on fixed evidence."""
    requested = str(policy or "evidence_only")
    canonical = normalize_policy_name(requested)
    ctx = str(context_status or "not_applicable")
    completed_media = get_completed_forensic_tracks(media_tracks)

    path: list[str] = [f"policy={requested}"]
    if canonical != requested:
        path.append(f"canonical_policy={canonical}")
    path.append(f"evidence_verdict={evidence_verdict}")
    path.append(f"context_status={ctx}")

    review_reasons: list[str] = []
    if ctx == "misleading":
        path.append("context_mismatch_flagged")
        review_reasons.append("context_mismatch")

    if canonical == "evidence_only":
        path.append("forensic_signal_excluded_by_default_S43")
        return FusionDecision(
            policy_requested=requested,
            policy_canonical=canonical,
            verdict=evidence_verdict,
            decision_path=path,
            gate_opened=False,
            review_flagged=bool(review_reasons),
            review_reasons=review_reasons,
        )

    is_manip = bool(claim.is_manipulation_claim)
    is_unresolved = evidence_verdict == "insufficient_evidence"
    has_completed = bool(completed_media)

    gate_open = False
    if canonical == "always_available":
        gate_open = has_completed
        if not gate_open:
            path.append("gate_closed:no_completed_detector")
    elif canonical == "unresolved_only":
        gate_open = is_unresolved and has_completed
        if not is_unresolved:
            path.append("gate_closed:evidence_already_resolved")
        elif not has_completed:
            path.append("gate_abstain:no_completed_detector_for_unresolved_claim")
    elif canonical == "relevance_only":
        if not is_manip:
            path.append("gate_closed:claim_is_not_about_media_manipulation")
        elif not has_completed:
            path.append("gate_abstain:no_completed_detector_for_manipulation_claim")
        else:
            gate_open = True
    elif canonical == "combined":
        if not is_manip:
            path.append("gate_closed:claim_is_not_about_media_manipulation")
        elif not is_unresolved:
            path.append("gate_closed:evidence_already_resolved")
        elif not has_completed:
            path.append("gate_abstain:no_completed_detector_for_manipulation_claim")
        else:
            gate_open = True

    if not gate_open:
        return FusionDecision(
            policy_requested=requested,
            policy_canonical=canonical,
            verdict=evidence_verdict,
            decision_path=path,
            gate_opened=False,
            review_flagged=bool(review_reasons),
            review_reasons=review_reasons,
        )

    if canonical in ("relevance_only", "combined"):
        path.append(f"gate_open:manipulation_claim_with_{len(completed_media)}_completed_track(s)")
    else:
        path.append(f"gate_open:{canonical}_with_{len(completed_media)}_completed_track(s)")

    final_verdict, downstream_notes = _apply_shared_forensic_rule(claim, evidence_verdict, completed_media)
    path.extend(downstream_notes)

    if ctx == "misleading" and canonical == "combined":
        path.append("context_mismatch_review")
        if "context_mismatch_review" not in review_reasons:
            review_reasons.append("context_mismatch_review")

    return FusionDecision(
        policy_requested=requested,
        policy_canonical=canonical,
        verdict=final_verdict,
        decision_path=path,
        gate_opened=True,
        review_flagged=bool(review_reasons),
        review_reasons=review_reasons,
    )


def apply_fusion_policy(
    policy: str,
    claim: ClaimReport,
    evidence_verdict: ClaimVerdict,
    media_tracks: list[TrackSignal],
    context_status: str,
) -> tuple[ClaimVerdict, list[str]]:
    """Backward-compatible fusion entrypoint returning (final_verdict, decision_path)."""
    decision = evaluate_fusion_decision(policy, claim, evidence_verdict, media_tracks, context_status)
    return decision.verdict, decision.decision_path


def extract_routing_features(
    claim: ClaimReport,
    evidence_verdict: ClaimVerdict,
    media_tracks: list[TrackSignal],
    context_status: str,
) -> list[float]:
    """Extract safe, non-leaking routing features for optional out-of-fold learned gating."""
    completed = get_completed_forensic_tracks(media_tracks)
    max_score = max((float(t.raw_score or 0.0) for t in completed), default=0.0)
    inconclusive = any(t.assessment == "inconclusive" for t in completed)
    return [
        1.0 if claim.is_manipulation_claim else 0.0,
        1.0 if completed else 0.0,
        float(np.clip(max_score, 0.0, 1.0)),
        1.0 if evidence_verdict == "insufficient_evidence" else 0.0,
        1.0 if context_status == "misleading" else 0.0,
        1.0 if inconclusive else 0.0,
    ]


def fit_oof_policy_router(
    rows: list[dict[str, Any]],
    *,
    n_folds: int = 5,
    min_samples: int = 30,
    min_groups: int = 5,
    threshold: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional group-disjoint out-of-fold learned gate helper using the shared downstream rule.

    Target for each row is 1 iff opening the forensic gate strictly beats evidence_only
    (i.e. `_apply_shared_forensic_rule` matches gold while `evidence_only` does not).
    Never uses filenames, source IDs, or gold labels as features. Honestly returns
    `insufficient_real_labels` when too few labeled records or disjoint groups exist.
    """
    n = len(rows)
    if n < min_samples:
        return {
            "status": "insufficient_real_labels",
            "fitted": False,
            "reason": f"Need at least {min_samples} real labeled rows for OOF routing (got {n}).",
            "n": n,
        }

    groups = [str(r.get("group_id") or r.get("event_group") or f"row_{i}") for i, r in enumerate(rows)]
    unique_groups = sorted(set(groups))
    if len(unique_groups) < min_groups:
        return {
            "status": "insufficient_real_labels",
            "fitted": False,
            "reason": f"Need at least {min_groups} disjoint groups for OOF routing (got {len(unique_groups)}).",
            "n": n,
            "n_groups": len(unique_groups),
        }

    X = np.asarray(
        [
            extract_routing_features(
                r["claim"],
                r["evidence_verdict"],
                r["media_tracks"],
                str(r.get("context_status") or "not_applicable"),
            )
            for r in rows
        ],
        dtype=np.float64,
    )
    gate_verdicts: list[ClaimVerdict] = []
    ev_verdicts: list[ClaimVerdict] = []
    gold_verdicts: list[str] = []
    y_list: list[int] = []
    for r in rows:
        completed = get_completed_forensic_tracks(r["media_tracks"])
        gv, _ = _apply_shared_forensic_rule(r["claim"], r["evidence_verdict"], completed)
        ev = r["evidence_verdict"]
        gold = str(r["gold_verdict"])
        gate_verdicts.append(gv)
        ev_verdicts.append(ev)
        gold_verdicts.append(gold)
        y_list.append(1 if (gv == gold and ev != gold) else 0)

    y = np.asarray(y_list, dtype=np.int64)
    if len(set(y.tolist())) < 2:
        return {
            "status": "insufficient_real_labels",
            "fitted": False,
            "reason": "Degenerate routing target: opening the gate never selectively improved over evidence_only (or always did).",
            "n": n,
            "n_groups": len(unique_groups),
            "positive_rate": round(float(np.mean(y)), 4),
        }

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    k = min(n_folds, len(unique_groups))
    gkf = GroupKFold(n_splits=k)
    oof_probs = np.zeros(n, dtype=np.float64)
    oof_preds: list[ClaimVerdict] = []

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        if len(set(y[train_idx].tolist())) < 2:
            oof_probs[val_idx] = float(np.mean(y[train_idx]))
            continue
        clf = LogisticRegression(max_iter=500, random_state=seed)
        clf.fit(X[train_idx], y[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

    gate_open_count = 0
    correct = 0
    for i in range(n):
        open_gate = bool(oof_probs[i] >= threshold)
        pred = gate_verdicts[i] if open_gate else ev_verdicts[i]
        oof_preds.append(pred)
        if open_gate:
            gate_open_count += 1
        if pred == gold_verdicts[i]:
            correct += 1

    ev_acc = sum(1 for e, g in zip(ev_verdicts, gold_verdicts) if e == g) / n
    return {
        "status": "completed",
        "fitted": True,
        "feature_names": list(_ROUTING_FEATURE_NAMES),
        "n": n,
        "n_groups": len(unique_groups),
        "n_folds": k,
        "threshold": threshold,
        "positive_rate": round(float(np.mean(y)), 4),
        "gate_open_count": gate_open_count,
        "gate_open_rate": round(gate_open_count / n, 4),
        "oof_accuracy": round(correct / n, 4),
        "evidence_only_accuracy": round(ev_acc, 4),
        "oof_delta_vs_evidence_only": round((correct / n) - ev_acc, 4),
        "oof_predictions": oof_preds,
    }
