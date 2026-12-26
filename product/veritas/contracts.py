"""Typed provider contracts for modular, replaceable Veritas components."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from veritas.schemas import ClaimReport, ClaimVerdict, EvidenceItem, TrackSignal


@dataclass
class DetectorOutput:
    assessment: str  # manipulation_indicated | no_signal_detected | inconclusive
    status: str  # completed | unavailable | failed | unsupported | inconclusive
    raw_score: float | None = None
    calibrated_probability: float | None = None
    calibration_status: str = "uncalibrated"
    provider: str = "unknown"
    model_revision: str = "none"
    detail: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EntailmentOutput:
    stance: str  # supports | refutes | neutral | insufficient
    raw_score: float | None = None
    calibrated_probability: float | None = None
    provider: str = "unknown"
    model_revision: str = "none"
    detail: str = ""


@runtime_checkable
class Preprocessor(Protocol):
    name: str

    def process(self, data: Any) -> Any: ...


@runtime_checkable
class FeatureEncoder(Protocol):
    name: str
    revision: str

    def encode(self, batch: Any) -> np.ndarray: ...


@runtime_checkable
class ImageDetector(Protocol):
    name: str
    revision: str

    def predict(self, image_rgb: np.ndarray, metadata: dict[str, Any] | None = None) -> DetectorOutput: ...


@runtime_checkable
class VideoDetector(Protocol):
    name: str
    revision: str

    def predict(
        self,
        frames_rgb: list[np.ndarray],
        timestamps_sec: list[float],
        face_mask: list[bool],
        metadata: dict[str, Any] | None = None,
    ) -> DetectorOutput: ...


@runtime_checkable
class AudioDetector(Protocol):
    name: str
    revision: str

    def predict(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int,
        metadata: dict[str, Any] | None = None,
    ) -> DetectorOutput: ...


@runtime_checkable
class EvidenceProvider(Protocol):
    name: str

    def retrieve(
        self,
        query: str,
        *,
        as_of: str | None = None,
        limit: int = 8,
        language: str | None = None,
        include_fixtures: bool = False,
    ) -> tuple[list[EvidenceItem], list[EvidenceItem]]: ...


@runtime_checkable
class Verifier(Protocol):
    name: str
    revision: str

    def verify_pair(self, claim: str, passage: str, language: str = "en") -> EntailmentOutput: ...


@runtime_checkable
class FusionPolicy(Protocol):
    name: str

    def combine(
        self,
        claim: ClaimReport,
        evidence_verdict: ClaimVerdict,
        media_tracks: list[TrackSignal],
        context_status: str,
    ) -> tuple[ClaimVerdict, list[str]]: ...


@runtime_checkable
class ExplanationBuilder(Protocol):
    name: str

    def explain(
        self,
        claim: ClaimReport,
        evidence: list[EvidenceItem],
        decision_path: list[str],
    ) -> str: ...
