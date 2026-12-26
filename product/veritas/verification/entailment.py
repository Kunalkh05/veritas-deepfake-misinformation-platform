"""Claim-evidence verification combining structured fact comparison and a pluggable neural Verifier."""
from __future__ import annotations

from veritas.contracts import Verifier
from veritas.schemas import ClaimReport, ClaimVerdict, EvidenceItem
from veritas.verification.structured import compare_claim_and_passage


def verify_claim_against_evidence(
    claim: ClaimReport,
    evidence: list[EvidenceItem],
    *,
    verifier: Verifier | None = None,
    as_of: str | None = None,
) -> tuple[ClaimVerdict, list[str], list[str], str]:
    """Return (verdict, supporting_ids, conflicting_ids, note)."""
    if claim.is_opinion:
        return "not_checkable", [], [], "Claim expresses a subjective opinion or value judgment rather than a verifiable fact (S65)."

    tw_status = claim.resolved_time_window.get("status")
    if tw_status == "unresolved_relative_date":
        return (
            "insufficient_evidence",
            [],
            [],
            "Claim uses a relative date (e.g. 'today'/'yesterday'/'आज') without an as_of time anchor; abstaining (X07).",
        )

    if not evidence:
        return (
            "insufficient_evidence",
            [],
            [],
            "No relevant dated evidence passages found within cutoff; missing evidence is not treated as refutation (S50).",
        )

    # Track independent source families (S40: copies count once)
    support_families: dict[str, str] = {}
    refute_families: dict[str, str] = {}
    cited_support: list[str] = []
    cited_refute: list[str] = []
    detail_notes: list[str] = []

    for ev in evidence:
        comp = compare_claim_and_passage(claim.text, ev.text, claim_entities=claim.entities, as_of=as_of)
        stance = comp.stance
        # Optional neural entailment signal can refine ambiguous/neutral pairs
        if verifier is not None and stance == "neutral":
            nli = verifier.verify_pair(claim.text, ev.text, language=claim.language)
            if nli.stance in ("supports", "refutes") and (nli.raw_score or 0.0) >= 0.72:
                stance = nli.stance
                detail_notes.append(f"{ev.id}: neural verifier={nli.stance} ({nli.raw_score:.2f})")
        elif verifier is not None and comp.conflicts:
            # Structured conflicts (date/location/quantity/negation) are explicit and retained
            detail_notes.append(f"{ev.id}: structured conflict ({'; '.join(comp.conflicts[:2])})")

        ev.stance = stance  # type: ignore[assignment]
        fam = (ev.source_family or ev.publisher or ev.source_id).lower()
        if stance == "supports":
            cited_support.append(ev.id)
            support_families.setdefault(fam, ev.id)
        elif stance == "refutes":
            cited_refute.append(ev.id)
            refute_families.setdefault(fam, ev.id)

    if support_families and refute_families:
        all_ids = cited_support + cited_refute
        return (
            "conflicting_evidence",
            all_ids,
            cited_refute,
            f"Independent sources disagree ({len(support_families)} supporting family vs {len(refute_families)} refuting family). "
            + ("; ".join(detail_notes[:3]) if detail_notes else ""),
        )
    if refute_families:
        return (
            "refuted",
            cited_refute,
            cited_refute,
            f"Refuted by {len(refute_families)} independent source family(ies). "
            + ("; ".join(detail_notes[:3]) if detail_notes else ""),
        )
    if support_families:
        return (
            "supported",
            cited_support,
            [],
            f"Supported by {len(support_families)} independent source family(ies). "
            + ("; ".join(detail_notes[:3]) if detail_notes else ""),
        )
    return (
        "insufficient_evidence",
        [],
        [],
        "Retrieved passages did not directly entail or refute the claim's specific entities/time window.",
    )
