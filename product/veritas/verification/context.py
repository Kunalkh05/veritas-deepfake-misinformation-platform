"""Context verification: who/what/when/where/event/source/possible_omission (S30/S31/S32/S44/N08/N10)."""
from __future__ import annotations

from datetime import datetime, timezone

from veritas.schemas import (
    ClaimReport,
    ContextFieldCheck,
    ContextReport,
    EvidenceItem,
    ProvenanceMatch,
)
from veritas.text.normalize import events_compatible, extract_structured_entities, tokenize_multilingual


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


def evaluate_context(
    *,
    media_present: bool,
    caption: str | None,
    as_of: str | None,
    provenance_matches: list[ProvenanceMatch],
    claims: list[ClaimReport],
    evidence: list[EvidenceItem],
    fusion_policy: str = "evidence_only",
) -> ContextReport:
    if not media_present and not caption:
        return ContextReport(status="not_applicable", summary="No media or caption supplied.", fusion_policy=fusion_policy)
    if not caption or not caption.strip():
        earliest = min(
            (m.earliest_published_at for m in provenance_matches if m.earliest_published_at),
            default=None,
        )
        return ContextReport(
            status="insufficient_evidence" if not provenance_matches else "consistent",
            summary="Media supplied without a caption; provenance recorded where matched." if provenance_matches else "No caption provided to evaluate contextual fit.",
            provenance_matches=provenance_matches,
            earliest_known_recording_bound=earliest,
            fusion_policy=fusion_policy,
        )

    c_ent = extract_structured_entities(caption, as_of=as_of)
    fields: list[ContextFieldCheck] = []
    conflicts: list[str] = []

    earliest_bound: str | None = None
    dated_matches = [m for m in provenance_matches if m.earliest_published_at]
    if dated_matches:
        dated_matches.sort(key=lambda m: m.earliest_published_at or "")
        earliest_bound = dated_matches[0].earliest_published_at

    # Compare claimed date against earliest known publication of matching media
    c_tw = c_ent.get("time_window") or {}
    c_start_dt = _parse_iso(c_tw.get("start"))
    bound_dt = _parse_iso(earliest_bound)

    if bound_dt is not None and c_start_dt is not None:
        if bound_dt.date() < c_start_dt.date():
            msg = f"Matching media was already published by {bound_dt.date().isoformat()}, which precedes the claimed date {c_start_dt.date().isoformat()} (bounds latest possible recording date)."
            conflicts.append(msg)
            fields.append(
                ContextFieldCheck(
                    field="when",
                    status="misleading",
                    claimed=c_start_dt.date().isoformat(),
                    observed=f"<= {bound_dt.date().isoformat()}",
                    reason=msg,
                )
            )
        else:
            fields.append(
                ContextFieldCheck(
                    field="when",
                    status="consistent",
                    claimed=c_start_dt.date().isoformat(),
                    observed=bound_dt.date().isoformat(),
                    reason="Earliest matched publication does not contradict claimed date.",
                )
            )
    elif c_tw.get("status") == "unresolved_relative_date":
        fields.append(
            ContextFieldCheck(
                field="when",
                status="insufficient_evidence",
                claimed=caption,
                observed=None,
                reason="Relative date expression has no as_of anchor.",
            )
        )
    else:
        fields.append(
            ContextFieldCheck(
                field="when",
                status="insufficient_evidence",
                claimed=str(c_tw.get("start") or "unspecified"),
                observed=earliest_bound,
                reason="No dated provenance match available to bound recording date.",
            )
        )

    # Compare claimed location vs provenance match original location
    c_locs = c_ent.get("locations") or []
    best_match = provenance_matches[0] if provenance_matches else None
    if best_match and best_match.original_location and c_locs:
        if best_match.original_location.lower() not in {x.lower() for x in c_locs}:
            msg = f"Location mismatch: caption states {c_locs}, but provenance match records '{best_match.original_location}'."
            conflicts.append(msg)
            fields.append(
                ContextFieldCheck(
                    field="where",
                    status="misleading",
                    claimed=", ".join(c_locs),
                    observed=best_match.original_location,
                    reason=msg,
                )
            )
        else:
            fields.append(
                ContextFieldCheck(
                    field="where",
                    status="consistent",
                    claimed=", ".join(c_locs),
                    observed=best_match.original_location,
                    reason="Caption location matches provenance record.",
                )
            )
    elif c_locs:
        fields.append(
            ContextFieldCheck(
                field="where",
                status="insufficient_evidence",
                claimed=", ".join(c_locs),
                observed=None,
                reason="No matched provenance location to corroborate or refute.",
            )
        )

    # Check event and who from provenance or evidence
    c_events = c_ent.get("events") or []
    if best_match and best_match.original_event and c_events:
        if not events_compatible(c_events, best_match.original_event):
            msg = f"Event mismatch: caption implies {c_events}, provenance records '{best_match.original_event}'."
            conflicts.append(msg)
            fields.append(
                ContextFieldCheck(
                    field="event",
                    status="misleading",
                    claimed=", ".join(c_events),
                    observed=best_match.original_event,
                    reason=msg,
                )
            )
        else:
            exact_event = best_match.original_event.lower() in {x.lower() for x in c_events}
            fields.append(
                ContextFieldCheck(
                    field="event",
                    status="consistent",
                    claimed=", ".join(c_events),
                    observed=best_match.original_event,
                    reason=(
                        "Event label matches provenance record."
                        if exact_event
                        else f"Event term {c_events} is compatible with provenance event '{best_match.original_event}'."
                    ),
                )
            )
    else:
        fields.append(
            ContextFieldCheck(
                field="event",
                status="insufficient_evidence",
                claimed=", ".join(c_events) if c_events else "unspecified",
                observed=best_match.original_event if best_match else None,
                reason="Insufficient provenance to verify event depiction (a reused clip does not prove whether a separate event occurred).",
            )
        )

    # What check: verify specific caption assertion (quantities, polarity, action) against provenance caption / evidence
    refuted_ev_ids = list(dict.fromkeys(eid for cl in claims if cl.verdict == "refuted" for eid in cl.evidence_ids))
    supported_ev_ids = list(dict.fromkeys(eid for cl in claims if cl.verdict == "supported" for eid in cl.evidence_ids))
    conflict_ev_ids = list(dict.fromkeys(eid for cl in claims if cl.verdict == "conflicting_evidence" for eid in cl.evidence_ids))
    what_status = "insufficient_evidence"
    what_observed: str | None = best_match.original_caption if best_match else None
    what_ev_ids: list[str] = []
    what_reason = "No provenance caption or decisive evidence available to verify the specific assertion."

    if refuted_ev_ids:
        what_status = "misleading"
        what_ev_ids = refuted_ev_ids
        what_reason = "Evidence passages refute factual details asserted in the caption."
    elif best_match and best_match.original_caption:
        p_ent = extract_structured_entities(best_match.original_caption, as_of=None)
        p_events = p_ent.get("events") or []
        what_conflicts: list[str] = []
        # Check quantity mismatches on matching explicit units
        for cq in (c_ent.get("quantities") or []):
            same_unit = [pq for pq in (p_ent.get("quantities") or []) if pq["unit"] == cq["unit"] and cq["unit"] != "count"]
            if same_unit and not any(
                abs(cq["value"] - pq["value"]) <= max(0.01, 0.02 * max(abs(cq["value"]), abs(pq["value"]), 1.0))
                for pq in same_unit
            ):
                what_conflicts.append(f"quantity mismatch ({cq['raw']} vs {same_unit[0]['raw']})")
        # Check topic/event incompatibility against original caption text
        if c_events and p_events and not any(events_compatible(c_events, pe) for pe in p_events):
            what_conflicts.append(f"subject mismatch ({c_events} vs {p_events})")
        # Token overlap for caption assertion check
        c_toks = {t for t in tokenize_multilingual(caption) if len(t) >= 3}
        p_toks = {t for t in tokenize_multilingual(best_match.original_caption) if len(t) >= 3}
        overlap = len(c_toks & p_toks) / max(1, len(c_toks))
        if bool(c_ent.get("negated")) != bool(p_ent.get("negated")) and overlap >= 0.4:
            what_conflicts.append("negation polarity mismatch with provenance caption")
        if what_conflicts:
            msg = f"Assertion mismatch ('what'): {'; '.join(what_conflicts)}."
            what_status = "misleading"
            what_reason = msg
            conflicts.append(msg)
        elif (c_events and p_events and any(events_compatible(c_events, pe) for pe in p_events)) or overlap >= 0.35:
            what_status = "consistent"
            what_reason = "Caption assertion aligns with matched provenance caption."
        else:
            what_status = "insufficient_evidence"
            what_reason = "Provenance caption lacks sufficient overlap to confirm the specific assertion."
    elif conflict_ev_ids:
        what_status = "insufficient_evidence"
        what_ev_ids = conflict_ev_ids
        what_reason = "Retrieved sources disagree on the specific factual assertion in the caption."
    elif supported_ev_ids:
        what_status = "consistent"
        what_ev_ids = supported_ev_ids
        what_reason = "Retrieved evidence supports the factual assertion in the caption."

    fields.append(
        ContextFieldCheck(
            field="what",
            status=what_status,  # type: ignore[arg-type]
            claimed=caption[:160],
            observed=what_observed[:160] if what_observed else None,
            reason=what_reason,
            evidence_ids=what_ev_ids,
        )
    )

    # Who & What & Source & Possible Omission (S44)
    c_ppl = c_ent.get("people") or []
    fields.append(
        ContextFieldCheck(
            field="who",
            status="insufficient_evidence",
            claimed=", ".join(c_ppl) if c_ppl else None,
            observed=None,
            reason="Biometric identification is intentionally disabled; identity claims require dated textual sources.",
        )
    )
    fields.append(
        ContextFieldCheck(
            field="source",
            status="consistent" if best_match else "insufficient_evidence",
            claimed=caption[:120],
            observed=best_match.publisher if best_match else None,
            reason=(
                f"Matched provenance record ({best_match.match_type}, hamming={best_match.hamming_distance})."
                + (" Near match requires human corroboration." if best_match.corroboration_required else "")
            )
            if best_match
            else "No matching media provenance entry found in local archive.",
        )
    )
    omission_note = (
        "Earlier publication date/context omitted from caption."
        if conflicts
        else "No omitted qualification detected in available evidence."
    )
    fields.append(
        ContextFieldCheck(
            field="possible_omission",
            status="misleading" if conflicts else "insufficient_evidence",
            claimed=None,
            observed=best_match.original_caption if best_match else None,
            reason=omission_note,
        )
    )

    # Overall status combining provenance conflicts and caption claim verdicts
    if conflicts:
        status = "misleading"
        summary = f"Context mismatch detected across {len(conflicts)} check(s): {conflicts[0]}"
    elif refuted_ev_ids:
        status = "misleading"
        summary = "Evidence passages refute factual details asserted in the caption."
    elif any(f.status == "consistent" for f in fields) and not any(cl.verdict == "conflicting_evidence" for cl in claims):
        status = "consistent"
        summary = "Available provenance and evidence are consistent with the caption context."
    else:
        status = "insufficient_evidence"
        summary = "Insufficient provenance or corroboration to confirm full context."

    return ContextReport(
        status=status,  # type: ignore[arg-type]
        summary=summary,
        conflicts=conflicts,
        fields=fields,
        provenance_matches=provenance_matches,
        earliest_known_recording_bound=earliest_bound,
        fusion_policy=fusion_policy,
    )
