"""Three runnable fusion policies: evidence_only (default, S43), always_included, relevance_gated (N03/N33)."""
from __future__ import annotations

from veritas.schemas import ClaimReport, ClaimVerdict, TrackSignal


def apply_fusion_policy(
    policy: str,
    claim: ClaimReport,
    evidence_verdict: ClaimVerdict,
    media_tracks: list[TrackSignal],
    context_status: str,
) -> tuple[ClaimVerdict, list[str]]:
    """Combine evidence verdict and forensic tracks under the requested policy.

    Key principle (S43 Tables 1-2, pp.21-22):
    - evidence_only (default): forensic scores NEVER alter factual event claim verdicts.
    - always_included: baseline comparator that lets manipulation_indicated flip or conflict claims.
    - relevance_gated: permits forensic signal ONLY when the claim explicitly asserts manipulation/authenticity,
      AND a completed, supported detector exists (otherwise abstains / keeps evidence verdict).
    """
    path = [f"policy={policy}", f"evidence_verdict={evidence_verdict}"]
    completed_media = [t for t in media_tracks if t.status == "completed" and t.raw_score is not None]
    any_manip = any(t.assessment == "manipulation_indicated" for t in completed_media)
    max_score = max((float(t.raw_score or 0.0) for t in completed_media), default=None)

    if policy == "evidence_only":
        path.append("forensic_signal_excluded_by_default_S43")
        return evidence_verdict, path

    if policy == "always_included":
        if any_manip and evidence_verdict in ("supported", "insufficient_evidence"):
            path.append(f"detector_override_triggered(max_score={max_score})")
            return ("conflicting_evidence" if evidence_verdict == "supported" else "refuted"), path
        path.append("no_manip_signal_kept_evidence_verdict")
        return evidence_verdict, path

    # relevance_gated (N03/N33)
    if not claim.is_manipulation_claim:
        path.append("gate_closed:claim_is_not_about_media_manipulation")
        return evidence_verdict, path

    if not completed_media:
        path.append("gate_abstain:no_completed_detector_for_manipulation_claim")
        return "insufficient_evidence" if evidence_verdict == "insufficient_evidence" else evidence_verdict, path

    path.append(f"gate_open:manipulation_claim_with_{len(completed_media)}_completed_track(s)")
    # Disclosed synthetic illustration check: if evidence supports the event and context says illustration, keep evidence verdict
    if "illustration" in claim.text.lower() and evidence_verdict == "supported":
        path.append("disclosed_illustration_does_not_overturn_supported_event")
        return evidence_verdict, path

    if any_manip:
        path.append(f"forensic_supports_manipulation_assertion(max_score={max_score})")
        return ("supported" if "fake" in claim.text.lower() or "synthetic" in claim.text.lower() or "ai" in claim.text.lower() or "manipulated" in claim.text.lower() else "refuted"), path
    # When low quality or inconclusive, do not force verdict
    if any(t.assessment == "inconclusive" for t in media_tracks):
        path.append("gate_abstain:inconclusive_media_quality")
        return "insufficient_evidence", path
    path.append("forensic_no_signal_detected")
    return evidence_verdict, path
