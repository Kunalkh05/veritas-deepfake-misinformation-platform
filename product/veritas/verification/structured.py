"""Bounded structured fact comparator for dates, quantities, units, locations, people, and negation (S54/S56)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from veritas.text.normalize import extract_structured_entities, tokenize_multilingual

STOP_CONTENT = {
    "the", "is", "are", "was", "were", "a", "an", "of", "in", "on", "at", "to", "for",
    "and", "or", "by", "with", "that", "this", "from", "as", "it", "be", "has", "have",
    "had", "been", "being", "about", "today", "yesterday", "into", "over", "after",
    "video", "photo", "image", "footage", "clip", "picture", "recorded", "taken", "shown",
}


@dataclass
class StructuredComparison:
    stance: str  # supports | refutes | neutral | insufficient
    score: float
    reasons: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)


def _content_overlap(a: str, b: str) -> float:
    ta = {t for t in tokenize_multilingual(a) if t not in STOP_CONTENT and len(t) >= 2}
    tb = {t for t in tokenize_multilingual(b) if t not in STOP_CONTENT and len(t) >= 2}
    if not ta:
        return 0.0
    return len(ta & tb) / len(ta)


def compare_claim_and_passage(
    claim_text: str,
    passage_text: str,
    *,
    claim_entities: dict[str, Any] | None = None,
    as_of: str | None = None,
) -> StructuredComparison:
    c_ent = claim_entities or extract_structured_entities(claim_text, as_of=as_of)
    p_ent = extract_structured_entities(passage_text, as_of=None)

    overlap = _content_overlap(claim_text, passage_text)
    if overlap < 0.25:
        return StructuredComparison(stance="neutral", score=round(overlap, 3), reasons=["low_lexical_overlap"])

    c_events = set(c_ent.get("events") or [])
    p_events = set(p_ent.get("events") or [])
    # Unrelated event/topic with only coincidental month/year tokens (e.g. Pune metro vs Nagpur flood) cannot refute
    if c_events and p_events and not (c_events & p_events) and overlap < 0.5:
        return StructuredComparison(stance="neutral", score=round(overlap, 3), reasons=["unrelated_event_topic"])
    if overlap < 0.40 and not (c_events and p_events and (c_events & p_events)):
        return StructuredComparison(stance="neutral", score=round(overlap, 3), reasons=["insufficient_topic_overlap"])

    reasons: list[str] = []
    conflicts: list[str] = []

    # Location check (S54/N10)
    c_locs = set(c_ent.get("locations") or [])
    p_locs = set(p_ent.get("locations") or [])
    if c_locs and p_locs and not (c_locs & p_locs):
        conflicts.append(f"location_mismatch: claimed {sorted(c_locs)} vs evidence {sorted(p_locs)}")

    # Date/year check (S54/N10)
    c_tw = c_ent.get("time_window") or {}
    p_tw = p_ent.get("time_window") or {}
    c_start = c_tw.get("start")
    p_start = p_tw.get("start")
    c_low = claim_text.lower()
    p_low = passage_text.lower()
    claim_about_media = any(w in c_low for w in ("clip", "video", "footage", "photo", "image", "picture", "recording", "recorded"))
    explicit_event_refute = any(
        k in p_low
        for k in (
            "debunked", "false claim", "hoax", "no evidence of", "did not occur",
            "misattributed", "खोटे", "फर्जी",
        )
    )
    explicit_media_refute = claim_about_media and any(
        k in p_low
        for k in ("is actually an old video", "is actually an old photo", "not recorded today", "reused from")
    )
    explicit_refute = explicit_event_refute or explicit_media_refute
    if c_start and p_start:
        c_day = str(c_start)[:10]
        p_day = str(p_start)[:10]
        c_yr, p_yr = c_day[:4], p_day[:4]
        if c_yr != p_yr:
            # Only treat year mismatch as refutation when passage explicitly refutes OR shares high event overlap
            # (an older 2021 flood article does not refute whether a separate 2026 flood occurred).
            if explicit_refute or overlap >= 0.55:
                conflicts.append(f"year_mismatch: claimed {c_yr} vs evidence {p_yr}")
            else:
                return StructuredComparison(
                    stance="neutral",
                    score=round(overlap, 3),
                    reasons=[f"different_year_event: claimed {c_yr} vs evidence {p_yr}"],
                )
        elif c_tw.get("status") == "resolved" and p_tw.get("status") == "resolved" and c_day != p_day:
            conflicts.append(f"date_mismatch: claimed {c_day} vs evidence {p_day}")
        else:
            reasons.append(f"time_consistent:{c_yr}")

    # Quantity check preserving units (S56): only compare matching units (avoid mixing e.g. stations vs crores)
    c_qty = c_ent.get("quantities") or []
    p_qty = p_ent.get("quantities") or []
    if c_qty and p_qty:
        for cq in c_qty:
            same_unit_p = [pq for pq in p_qty if pq["unit"] == cq["unit"] and cq["unit"] != "count"]
            if not same_unit_p:
                continue
            if any(abs(cq["value"] - pq["value"]) <= max(0.01, 0.02 * max(abs(cq["value"]), abs(pq["value"]), 1.0)) for pq in same_unit_p):
                reasons.append(f"quantity_matched:{cq['raw']}")
            else:
                conflicts.append(f"quantity_mismatch: claimed '{cq['raw']}' vs evidence '{same_unit_p[0]['raw']}'")

    # People check (S32/N10)
    c_ppl = set(c_ent.get("people") or [])
    p_ppl = set(p_ent.get("people") or [])
    if c_ppl and p_ppl and not (c_ppl & p_ppl):
        conflicts.append(f"person_mismatch: claimed {sorted(c_ppl)} vs evidence {sorted(p_ppl)}")

    # Negation polarity check (N11/S54)
    c_neg = bool(c_ent.get("negated"))
    p_neg = bool(p_ent.get("negated"))
    if explicit_refute and overlap >= 0.35:
        conflicts.append("explicit_refutation_in_evidence")
    elif c_neg != p_neg and overlap >= 0.45:
        conflicts.append("negation_polarity_conflict")

    if conflicts:
        # Distinguish genuine contradiction (same event/topic) from unrelated passage
        c_events = set(c_ent.get("events") or [])
        p_events = set(p_ent.get("events") or [])
        if c_events and p_events and (c_events & p_events):
            reasons.append("shared_event_with_conflicting_details")
        return StructuredComparison(
            stance="refutes",
            score=round(min(0.95, 0.5 + 0.4 * overlap), 3),
            reasons=reasons,
            conflicts=conflicts,
        )

    if overlap >= 0.45:
        return StructuredComparison(
            stance="supports",
            score=round(min(0.95, 0.45 + 0.5 * overlap), 3),
            reasons=reasons + [f"content_overlap:{overlap:.2f}"],
            conflicts=[],
        )
    return StructuredComparison(stance="neutral", score=round(overlap, 3), reasons=["insufficient_alignment"])
