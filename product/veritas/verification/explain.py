"""Deterministic passage-linked explanation builder (never fabricates citations)."""
from __future__ import annotations

from veritas.schemas import ClaimReport, EvidenceItem


def build_claim_explanation(
    claim: ClaimReport,
    evidence_by_id: dict[str, EvidenceItem],
    base_note: str,
    decision_path: list[str],
) -> str:
    parts = [f"Verdict: {claim.verdict}."]
    if base_note:
        parts.append(base_note.strip())
    cited = [evidence_by_id[eid] for eid in claim.evidence_ids if eid in evidence_by_id]
    if cited:
        refs = [
            f"[{e.id}: {e.publisher}, {e.published_at[:10] if e.published_at else 'undated'}, stance={e.stance}]"
            for e in cited[:4]
        ]
        parts.append("Evidence cited: " + "; ".join(refs) + ".")
    elif claim.verdict == "insufficient_evidence":
        parts.append("No verified passage citation supports a conclusive verdict.")
    if claim.fusion_policy_applied != "evidence_only":
        parts.append(f"Fusion path: {' -> '.join(decision_path)}.")
    return " ".join(parts)
