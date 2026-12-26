"""Dataset manifest validation and strict leakage assertions (S01/S03/S14/S19/S21/N28/X01)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class LeakageError(ValueError):
    """Raised when train/val/calibration/test splits share protected group IDs."""


REQUIRED_FIELDS = {"sample_id", "split", "hash", "license", "source_group", "label"}
VALID_SPLITS = {"train", "val", "calibration", "test", "external_test"}


@dataclass
class ManifestRecord:
    sample_id: str
    split: str
    hash: str
    license: str
    source_group: str
    label: str
    identity_group: str | None = None
    event_group: str | None = None
    parent_media_id: str | None = None
    translation_group: str | None = None
    generator: str | None = None
    edit_type: str | None = None
    language: str = "en"
    period: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def load_manifest(path: Path) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            missing = REQUIRED_FIELDS - set(obj.keys())
            if missing:
                raise ValueError(f"Line {lineno} missing required manifest fields: {sorted(missing)}")
            if obj["split"] not in VALID_SPLITS:
                raise ValueError(f"Line {lineno} invalid split: {obj['split']}")
            known = {
                "sample_id", "split", "hash", "license", "source_group", "label",
                "identity_group", "event_group", "parent_media_id", "translation_group",
                "generator", "edit_type", "language", "period",
            }
            records.append(
                ManifestRecord(
                    sample_id=str(obj["sample_id"]),
                    split=str(obj["split"]),
                    hash=str(obj["hash"]),
                    license=str(obj["license"]),
                    source_group=str(obj["source_group"]),
                    label=str(obj["label"]),
                    identity_group=obj.get("identity_group"),
                    event_group=obj.get("event_group"),
                    parent_media_id=obj.get("parent_media_id"),
                    translation_group=obj.get("translation_group"),
                    generator=obj.get("generator"),
                    edit_type=obj.get("edit_type"),
                    language=str(obj.get("language") or "en"),
                    period=obj.get("period"),
                    extra={k: v for k, v in obj.items() if k not in known},
                )
            )
    return records


def assert_no_leakage(records: list[ManifestRecord], *, enforce_generator_disjoint: bool = False) -> None:
    """Reject overlaps across splits for hashes, parent media, identities, events, translations, and sources."""
    groups_to_check = [
        ("hash", lambda r: r.hash),
        ("parent_media_id", lambda r: r.parent_media_id),
        ("identity_group", lambda r: r.identity_group),
        ("event_group", lambda r: r.event_group),
        ("translation_group", lambda r: r.translation_group),
        ("source_group", lambda r: r.source_group),
    ]
    if enforce_generator_disjoint:
        groups_to_check.append(("generator", lambda r: r.generator))

    for gname, getter in groups_to_check:
        seen: dict[str, set[str]] = {}
        for r in records:
            val = getter(r)
            if not val:
                continue
            key = str(val).strip().lower()
            if not key:
                continue
            seen.setdefault(key, set()).add(r.split)
        for key, splits in seen.items():
            if len(splits) > 1:
                raise LeakageError(
                    f"Split leakage detected on {gname}={key!r}: appears in {sorted(splits)}"
                )


def split_digest(records: list[ManifestRecord]) -> str:
    items = sorted(f"{r.split}:{r.sample_id}:{r.hash}:{r.label}" for r in records)
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()
