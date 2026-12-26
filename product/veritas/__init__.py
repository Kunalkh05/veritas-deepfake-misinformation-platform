"""Public Veritas Python library interface (no server required)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from veritas.config import Settings
from veritas.engine import Engine
from veritas.schemas import AnalysisReport, SCHEMA_VERSION

__all__ = [
    "Engine",
    "Settings",
    "AnalysisReport",
    "SCHEMA_VERSION",
    "detect_image",
    "detect_video",
    "detect_audio",
    "verify_claim",
    "verify_context",
]


def detect_image(
    media: str | Path | bytes,
    *,
    media_filename: str | None = None,
    engine: Engine | None = None,
) -> AnalysisReport:
    return (engine or Engine()).analyze(media=media, media_filename=media_filename, media_type="image")


def detect_video(
    media: str | Path | bytes,
    *,
    media_filename: str | None = None,
    engine: Engine | None = None,
) -> AnalysisReport:
    return (engine or Engine()).analyze(media=media, media_filename=media_filename, media_type="video")


def detect_audio(
    media: str | Path | bytes,
    *,
    media_filename: str | None = None,
    engine: Engine | None = None,
) -> AnalysisReport:
    return (engine or Engine()).analyze(media=media, media_filename=media_filename, media_type="audio")


def verify_claim(
    claim: str,
    *,
    language: str | None = None,
    as_of: str | None = None,
    evidence: list[dict[str, Any]] | None = None,
    fusion_policy: str | None = None,
    use_fixtures: bool = False,
    engine: Engine | None = None,
) -> AnalysisReport:
    return (engine or Engine()).analyze(
        claim=claim,
        language=language,
        as_of=as_of,
        evidence=evidence,
        fusion_policy=fusion_policy,
        use_fixtures=use_fixtures,
    )


def verify_context(
    media: str | Path | bytes,
    caption: str,
    *,
    media_filename: str | None = None,
    language: str | None = None,
    as_of: str | None = None,
    evidence: list[dict[str, Any]] | None = None,
    fusion_policy: str | None = None,
    use_fixtures: bool = False,
    engine: Engine | None = None,
) -> AnalysisReport:
    return (engine or Engine()).analyze(
        media=media,
        media_filename=media_filename,
        claim=caption,
        caption=caption,
        language=language,
        as_of=as_of,
        evidence=evidence,
        fusion_policy=fusion_policy,
        use_fixtures=use_fixtures,
    )
