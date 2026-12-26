"""Exact SHA-256 and perceptual dHash/pHash image/keyframe provenance matcher (S31/X06/N08)."""
from __future__ import annotations

from veritas.media.image import hamming_hex
from veritas.retrieval.store import VeritasStore
from veritas.schemas import ProvenanceMatch


def match_media_provenance(
    store: VeritasStore,
    *,
    sha256: str,
    dhash: str,
    phash: str,
    max_hamming: int = 10,
    include_fixtures: bool = False,
) -> list[ProvenanceMatch]:
    """Match uploaded image/keyframe against local provenance archive."""
    records = store.list_media_provenance(include_fixtures=include_fixtures)
    matches: list[ProvenanceMatch] = []
    for rec in records:
        if rec["sha256"] == sha256:
            matches.append(
                ProvenanceMatch(
                    asset_id=rec["asset_id"],
                    match_type="exact_sha256",
                    hamming_distance=0,
                    earliest_published_at=rec.get("earliest_published_at"),
                    source_url=rec.get("source_url"),
                    publisher=rec.get("publisher"),
                    original_caption=rec.get("original_caption"),
                    original_event=rec.get("original_event"),
                    original_location=rec.get("original_location"),
                    corroboration_required=False,
                )
            )
            continue
        dd = hamming_hex(dhash, rec["dhash"])
        pd = hamming_hex(phash, rec["phash"])
        best_d = min(dd, pd)
        if best_d <= max_hamming:
            mtype = "perceptual_dhash" if dd <= pd else "perceptual_phash"
            matches.append(
                ProvenanceMatch(
                    asset_id=rec["asset_id"],
                    match_type=mtype,
                    hamming_distance=best_d,
                    earliest_published_at=rec.get("earliest_published_at"),
                    source_url=rec.get("source_url"),
                    publisher=rec.get("publisher"),
                    original_caption=rec.get("original_caption"),
                    original_event=rec.get("original_event"),
                    original_location=rec.get("original_location"),
                    corroboration_required=True,
                )
            )
    matches.sort(key=lambda m: (0 if m.match_type == "exact_sha256" else 1, m.hamming_distance))
    return matches
