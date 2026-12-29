"""Exact SHA-256 and perceptual dHash/pHash image/keyframe provenance matcher (S31/X06/N08)."""
from __future__ import annotations

from veritas.media.image import hamming_hex
from veritas.retrieval.store import VeritasStore
from veritas.schemas import ProvenanceMatch


def is_low_entropy_hash(
    hex_hash: str | None,
    *,
    kind: str = "dhash",
    min_minority_bits: int = 3,
) -> bool:
    """Return True for degenerate/flat perceptual hashes that collide across unrelated uniform images."""
    if not hex_hash or not isinstance(hex_hash, str):
        return True
    s = hex_hash.strip().lower()
    if len(s) != 16:
        return True
    try:
        val = int(s, 16)
    except ValueError:
        return True
    n_bits = len(s) * 4
    total_ones = val.bit_count()
    if min(total_ones, n_bits - total_ones) < min_minority_bits:
        return True
    if kind == "phash":
        # Ignore DC coefficient (MSB) because solid bright images set only the DC bit (e.g. 8000000000000000).
        ac_bits = n_bits - 1
        ac_val = val & ((1 << ac_bits) - 1)
        ac_ones = ac_val.bit_count()
        if min(ac_ones, ac_bits - ac_ones) < min_minority_bits:
            return True
    return False


def match_media_provenance(
    store: VeritasStore,
    *,
    sha256: str,
    dhash: str,
    phash: str,
    max_hamming: int = 10,
    include_fixtures: bool = False,
    min_hash_minority_bits: int = 3,
) -> list[ProvenanceMatch]:
    """Match uploaded image/keyframe against local provenance archive.

    Exact SHA-256 matching always runs. Perceptual dHash/pHash matching guards against
    low-entropy/flat-image collisions (e.g. solid-color PNGs sharing 0x0000.../0x8000...).
    """
    records = store.list_media_provenance(include_fixtures=include_fixtures)
    matches: list[ProvenanceMatch] = []
    q_dhash_ok = not is_low_entropy_hash(dhash, kind="dhash", min_minority_bits=min_hash_minority_bits)
    q_phash_ok = not is_low_entropy_hash(phash, kind="phash", min_minority_bits=min_hash_minority_bits)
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
        candidates: list[tuple[int, str]] = []
        rec_dhash = rec.get("dhash")
        rec_phash = rec.get("phash")
        if q_dhash_ok and not is_low_entropy_hash(rec_dhash, kind="dhash", min_minority_bits=min_hash_minority_bits):
            candidates.append((hamming_hex(dhash, rec_dhash), "perceptual_dhash"))
        if q_phash_ok and not is_low_entropy_hash(rec_phash, kind="phash", min_minority_bits=min_hash_minority_bits):
            candidates.append((hamming_hex(phash, rec_phash), "perceptual_phash"))
        if not candidates:
            continue
        best_d, mtype = min(candidates, key=lambda x: x[0])
        if best_d <= max_hamming:
            matches.append(
                ProvenanceMatch(
                    asset_id=rec["asset_id"],
                    match_type=mtype,  # type: ignore[arg-type]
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
