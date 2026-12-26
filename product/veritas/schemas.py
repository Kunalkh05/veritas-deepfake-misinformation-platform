"""Versioned Pydantic v2 response schemas and JSON Schema export for Veritas."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0.0"

ModuleStatus = Literal["completed", "unavailable", "failed", "unsupported", "inconclusive", "skipped"]
MediaAssessmentLabel = Literal["manipulation_indicated", "no_signal_detected", "inconclusive"]
ContextLabel = Literal["consistent", "misleading", "insufficient_evidence", "not_applicable"]
ClaimVerdict = Literal["supported", "refuted", "conflicting_evidence", "insufficient_evidence", "not_checkable"]
EvidenceOrigin = Literal["human_curated", "fact_check", "generated", "local_fixture", "user_supplied", "public_fetch"]
StanceLabel = Literal["supports", "refutes", "neutral", "insufficient"]


class ModuleState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: ModuleStatus
    provider: str | None = None
    model_revision: str | None = None
    elapsed_ms: float = 0.0
    detail: str = ""
    warnings: list[str] = Field(default_factory=list)


class TimeRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_sec: float
    end_sec: float
    label: str | None = None
    score: float | None = None


class TrackSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track: str  # synthesis, facial_edits, speech, av_alignment, metadata, provenance
    modality: Literal["image", "video", "audio", "av", "text"]
    assessment: MediaAssessmentLabel
    status: ModuleStatus
    raw_score: float | None = None
    calibrated_probability: float | None = None
    calibration_status: str = "uncalibrated"
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    quality: str | None = None
    time_ranges: list[TimeRange] = Field(default_factory=list)
    detail: str = ""
    provider: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ExtractedTextSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["ocr", "asr", "caption", "manual"]
    text: str
    language: str = "unknown"
    start_sec: float | None = None
    end_sec: float | None = None
    region: dict[str, int] | None = None
    confidence: float | None = None


class MediaReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    present: bool = False
    media_type: Literal["image", "video", "audio", "none"] = "none"
    sha256: str | None = None
    phash: str | None = None
    byte_size: int = 0
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    sample_rate_hz: int | None = None
    face_tracks_detected: int | None = None
    frame_sample_count: int | None = None
    overall_assessment: MediaAssessmentLabel = "inconclusive"
    descriptive_metadata: dict[str, Any] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    tracks: list[TrackSignal] = Field(default_factory=list)
    extracted_text: list[ExtractedTextSegment] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ContextFieldCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: Literal["who", "what", "when", "where", "event", "source", "possible_omission"]
    status: ContextLabel
    claimed: str | None = None
    observed: str | None = None
    reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class ProvenanceMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    match_type: Literal["exact_sha256", "perceptual_dhash", "perceptual_phash"]
    hamming_distance: int = 0
    earliest_published_at: str | None = None
    source_url: str | None = None
    publisher: str | None = None
    original_caption: str | None = None
    original_event: str | None = None
    original_location: str | None = None
    corroboration_required: bool = False


class ContextReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ContextLabel = "not_applicable"
    summary: str = ""
    conflicts: list[str] = Field(default_factory=list)
    fields: list[ContextFieldCheck] = Field(default_factory=list)
    provenance_matches: list[ProvenanceMatch] = Field(default_factory=list)
    earliest_known_recording_bound: str | None = None
    fusion_policy: str = "evidence_only"


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source_id: str
    passage_id: str
    title: str = ""
    text: str
    publisher: str = "unknown"
    canonical_url: str | None = None
    published_at: str | None = None
    retrieved_at: str | None = None
    language: str = "unknown"
    source_family: str = "unknown"
    origin: EvidenceOrigin = "human_curated"
    retrieval_score: float = 0.0
    stance: StanceLabel = "neutral"
    duplicate_group: str | None = None
    is_primary_in_group: bool = True
    excluded_reason: str | None = None
    structured_facts: dict[str, Any] = Field(default_factory=dict)


class ClaimReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    language: str = "unknown"
    origin_source: Literal["manual", "caption", "ocr", "asr"] = "manual"
    origin_span: list[int] | None = None
    origin_time_range: TimeRange | None = None
    is_opinion: bool = False
    is_manipulation_claim: bool = False
    resolved_time_window: dict[str, str | None] = Field(default_factory=dict)
    verdict: ClaimVerdict = "insufficient_evidence"
    evidence_only_verdict: ClaimVerdict = "insufficient_evidence"
    fusion_policy_applied: str = "evidence_only"
    fusion_decision_path: list[str] = Field(default_factory=list)
    raw_score: float | None = None
    calibrated_probability: float | None = None
    calibration_status: str = "uncalibrated"
    explanation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    entities: dict[str, Any] = Field(default_factory=dict)


class CapabilitiesSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str
    offline_only: bool
    image_forensics: str
    video_forensics: str
    audio_forensics: str
    ocr: str
    asr: str
    retrieval: str
    entailment: str
    public_fetch_enabled: bool = False
    languages_supported: list[str] = Field(default_factory=lambda: ["en", "hi", "mr", "hi-Latn"])


class AnalysisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    request_id: str
    created_at: str
    as_of: str | None = None
    provenance_tag: Literal["live", "sample_fixture", "test_corpus"] = "live"
    profile: str = "offline"
    fusion_policy: str = "evidence_only"
    model_revisions: dict[str, str] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    capabilities: CapabilitiesSummary
    modules: list[ModuleState] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    media: MediaReport = Field(default_factory=MediaReport)
    context: ContextReport = Field(default_factory=ContextReport)
    claims: list[ClaimReport] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    excluded_evidence: list[EvidenceItem] = Field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AnalyzeTextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, max_length=10_000)
    language: str | None = None
    as_of: str | None = None
    fusion_policy: Literal["evidence_only", "always_included", "relevance_gated"] | None = None
    evidence: list[dict[str, Any]] | None = None
    use_fixtures: bool = False


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    state: Literal["queued", "running", "completed", "failed", "cancelled"]
    progress: float = Field(ge=0.0, le=1.0)
    poll_interval_ms: int = 500
    created_at: str
    updated_at: str
    expires_at: str
    attempts: int = 0
    error: str | None = None
    result: AnalysisReport | None = None


def export_json_schema(output_path: Path | None = None) -> dict[str, Any]:
    schema = AnalysisReport.model_json_schema()
    schema["$id"] = f"https://veritas.local/schemas/report.{SCHEMA_VERSION}.json"
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return schema
