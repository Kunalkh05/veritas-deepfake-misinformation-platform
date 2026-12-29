"""Unified Veritas Engine: single inference path used by Python SDK, CLI, FastAPI service, and worker."""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

from veritas.config import Settings
from veritas.contracts import AudioDetector, ImageDetector, Verifier, VideoDetector
from veritas.media.audio import assess_av_alignment_heuristic, decode_audio_bytes
from veritas.media.extraction import run_local_asr, run_ocr
from veritas.media.image import decode_image_safely
from veritas.media.safety import ensure_safe_path, validate_media_bytes
from veritas.media.video import decode_and_sample_video
from veritas.registry import AssetManifest, ModelRegistry
from veritas.retrieval.bm25 import BM25EvidenceProvider
from veritas.retrieval.ingest import ingest_jsonl
from veritas.retrieval.matcher import match_media_provenance
from veritas.retrieval.store import VeritasStore, utcnow_iso
from veritas.schemas import (
    AnalysisReport,
    CapabilitiesSummary,
    ClaimReport,
    EvidenceItem,
    ExtractedTextSegment,
    MediaAssessmentLabel,
    MediaReport,
    ModuleState,
    TimeRange,
    TrackSignal,
)
from veritas.text.claims import extract_claims
from veritas.verification.context import evaluate_context
from veritas.verification.entailment import verify_claim_against_evidence
from veritas.verification.explain import build_claim_explanation
from veritas.verification.fusion import VALID_POLICY_NAMES, evaluate_fusion_decision

FIXTURE_CORPUS_PATH = Path(__file__).resolve().parent / "fixtures" / "test_corpus.jsonl"


def _compute_overall_media(tracks: list[TrackSignal]) -> MediaAssessmentLabel:
    # Exclude descriptive-only metadata track so real detector results aren't masked as inconclusive
    completed = [t for t in tracks if t.status == "completed" and t.track != "metadata"]
    if not completed:
        return "inconclusive"
    if any(t.assessment == "manipulation_indicated" for t in completed):
        return "manipulation_indicated"
    if all(t.assessment == "no_signal_detected" for t in completed):
        return "no_signal_detected"
    return "inconclusive"


class Engine:
    """Reusable, server-free Veritas inference engine."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        registry: ModelRegistry | None = None,
        store: VeritasStore | None = None,
        image_detector: ImageDetector | None = None,
        video_detector: VideoDetector | None = None,
        audio_detector: AudioDetector | None = None,
        verifier: Verifier | None = None,
        enable_ocr: bool = True,
        enable_asr: bool = False,
        model_profile: str | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.model_profile = (
            model_profile or os.environ.get("VERITAS_MODEL_PROFILE") or "own_weights"
        ).strip().lower()
        self.store = store or VeritasStore(self.settings.db_path)
        self.registry = registry or self._build_default_registry()
        self.retriever = BM25EvidenceProvider(self.store)
        self._image_detector = image_detector
        self._video_detector = video_detector
        self._audio_detector = audio_detector
        self._verifier = verifier
        self.enable_ocr = enable_ocr
        self.enable_asr = enable_asr

    def _build_default_registry(self) -> ModelRegistry:
        reg = ModelRegistry(
            model_dir=self.settings.model_dir,
            memory_budget_mb=self.settings.memory_budget_mb,
            offline_only=self.settings.is_offline,
            model_profile=self.model_profile,
        )
        reg.register(
            AssetManifest(
                asset_id="veritas_multibranch_cnn_v1",
                task="image_synthesis",
                provider="veritas_local",
                source="original:veritas/models/image_forensics.py",
                revision="0.1.0",
                license="MIT",
                weight_filename="image_cnn.pt",
                weight_format="torch_state_dict",
                input_shape="(B,3,128,128)+(B,1,128,128)+(B,3,128,128)",
                preprocessing={"resize": [128, 128], "rgb_norm": "[-1,1]", "fft": "log1p_zscore", "hp": "laplacian_3x3"},
                label_mapping={"0": "no_signal_detected", "1": "manipulation_indicated"},
                training_provenance="requires_real_dataset_training",
                calibration_status="uncalibrated",
                decision_thresholds={"manipulation_indicated": 0.5},
                estimated_memory_mb=64,
                local_only_allowed=True,
                weight_origin="own_weights",
            ),
            loader=self._load_image_cnn,
            make_active=True,
        )
        reg.register(
            AssetManifest(
                asset_id="veritas_temporal_attention_v1",
                task="video_forgery",
                provider="veritas_local",
                source="original:veritas/models/video_forensics.py",
                revision="0.1.0",
                license="MIT",
                weight_filename="video_temporal.pt",
                weight_format="torch_state_dict",
                input_shape="(B,T,64)",
                preprocessing={"frame_budget": self.settings.max_video_frames, "encoder": "FrameStatEncoder"},
                label_mapping={"0": "no_signal_detected", "1": "manipulation_indicated"},
                training_provenance="requires_real_dataset_training",
                calibration_status="uncalibrated",
                decision_thresholds={"manipulation_indicated": 0.5},
                estimated_memory_mb=64,
                local_only_allowed=True,
                weight_origin="own_weights",
            ),
            loader=self._load_video_head,
            make_active=True,
        )
        reg.register(
            AssetManifest(
                asset_id="veritas_spectrogram_cnn_v1",
                task="audio_spoof",
                provider="veritas_local",
                source="original:veritas/models/audio_forensics.py",
                revision="0.1.0",
                license="MIT",
                weight_filename="audio_cnn.pt",
                weight_format="torch_state_dict",
                input_shape="(B,1,40,128)",
                preprocessing={"sample_rate_hz": 16000, "n_mels": 40, "n_fft": 512, "hop_length": 160},
                label_mapping={"0": "no_signal_detected", "1": "manipulation_indicated"},
                training_provenance="requires_real_dataset_training",
                calibration_status="uncalibrated",
                decision_thresholds={"manipulation_indicated": 0.5},
                estimated_memory_mb=64,
                local_only_allowed=True,
                weight_origin="own_weights",
            ),
            loader=self._load_audio_cnn,
            make_active=True,
        )
        reg.register(
            AssetManifest(
                asset_id="veritas_evidence_pair_nn_v1",
                task="entailment",
                provider="veritas_local",
                source="original:veritas/models/text_verifier.py",
                revision="0.1.0",
                license="MIT",
                weight_filename="text_verifier.pt",
                weight_format="torch_state_dict",
                supported_languages=["en", "hi", "mr", "hi-Latn"],
                input_shape="(B,64)x2",
                preprocessing={"tokenizer": "HashingMultilingualTokenizer(4096,64)"},
                label_mapping={"0": "supports", "1": "refutes", "2": "neutral"},
                training_provenance="requires_real_dataset_training",
                calibration_status="uncalibrated",
                decision_thresholds={"neural_override": 0.72},
                estimated_memory_mb=64,
                local_only_allowed=True,
                weight_origin="own_weights",
            ),
            loader=self._load_text_verifier,
            make_active=True,
        )
        return reg

    @staticmethod
    def _load_image_cnn(manifest: AssetManifest, path: Path | None) -> ImageDetector:
        import torch
        from veritas.models.image_forensics import ImageCNNDetectorAdapter, MultiBranchImageCNN

        assert path is not None
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        model = MultiBranchImageCNN(use_fft=cfg.get("use_fft", True), use_highpass=cfg.get("use_highpass", True))
        model.load_state_dict(ckpt["state_dict"])
        return ImageCNNDetectorAdapter(
            model,
            name=manifest.asset_id,
            revision=manifest.revision,
            threshold=float(ckpt.get("threshold", 0.5)),
            calibration_status=str(ckpt.get("calibration_status", "uncalibrated")),
            is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        )

    @staticmethod
    def _load_video_head(manifest: AssetManifest, path: Path | None) -> VideoDetector:
        import torch
        from veritas.models.video_forensics import TemporalAttentionHead, TemporalPoolingHead, VideoTemporalDetectorAdapter

        assert path is not None
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        arch = ckpt.get("config", {}).get("arch", "attention")
        model = TemporalPoolingHead() if arch == "pooling" else TemporalAttentionHead()
        model.load_state_dict(ckpt["state_dict"])
        return VideoTemporalDetectorAdapter(
            model,
            name=manifest.asset_id,
            revision=manifest.revision,
            threshold=float(ckpt.get("threshold", 0.5)),
            is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        )

    @staticmethod
    def _load_audio_cnn(manifest: AssetManifest, path: Path | None) -> AudioDetector:
        import torch
        from veritas.models.audio_forensics import AudioCNNDetectorAdapter, SpectrogramCNN

        assert path is not None
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = SpectrogramCNN()
        model.load_state_dict(ckpt["state_dict"])
        return AudioCNNDetectorAdapter(
            model,
            name=manifest.asset_id,
            revision=manifest.revision,
            threshold=float(ckpt.get("threshold", 0.5)),
            is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        )

    @staticmethod
    def _load_text_verifier(manifest: AssetManifest, path: Path | None) -> Verifier:
        import torch
        from veritas.models.text_verifier import EvidencePairClassifier, EvidencePairVerifierAdapter

        assert path is not None
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = EvidencePairClassifier()
        model.load_state_dict(ckpt["state_dict"])
        return EvidencePairVerifierAdapter(
            model,
            name=manifest.asset_id,
            revision=manifest.revision,
            is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        )

    def ensure_test_corpus_loaded(self) -> dict[str, int]:
        if FIXTURE_CORPUS_PATH.is_file():
            return ingest_jsonl(self.store, FIXTURE_CORPUS_PATH, is_fixture=True)
        return {"documents": 0, "passages": 0, "media_provenance": 0}

    def _capabilities(self) -> CapabilitiesSummary:
        manifests = {m["task"]: m for m in self.registry.list_manifests() if m["active_for_task"]}
        def _status(task: str, injected: Any) -> str:
            if injected is not None:
                return "completed_injected"
            m = manifests.get(task)
            if m and m["available"]:
                return "available"
            return "unavailable"

        return CapabilitiesSummary(
            profile=self.settings.profile,
            offline_only=self.settings.is_offline,
            image_forensics=_status("image_synthesis", self._image_detector),
            video_forensics=_status("video_forgery", self._video_detector),
            audio_forensics=_status("audio_spoof", self._audio_detector),
            ocr="available" if self.enable_ocr else "skipped",
            asr="optional_not_configured" if not self.enable_asr else "configured",
            retrieval="available_bm25_sqlite",
            entailment=_status("entailment", self._verifier),
            public_fetch_enabled=self.settings.allow_public_fetch,
        )

    def analyze(
        self,
        *,
        media: str | Path | bytes | None = None,
        media_filename: str | None = None,
        media_type: str | None = None,
        claim: str | None = None,
        caption: str | None = None,
        language: str | None = None,
        as_of: str | None = None,
        evidence: list[dict[str, Any]] | None = None,
        fusion_policy: str | None = None,
        use_fixtures: bool = False,
        provenance_tag: str = "live",
    ) -> AnalysisReport:
        t_total = time.perf_counter()
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        policy = fusion_policy or self.settings.fusion_policy
        if policy not in VALID_POLICY_NAMES:
            policy = "evidence_only"

        modules: list[ModuleState] = []
        warnings: list[str] = []
        limitations: list[str] = [
            "No global truth percentage is produced; media manipulation, contextual fit, and factual claim verdicts are reported separately.",
            "Raw detector scores are uncalibrated unless explicitly marked calibrated with a disjoint calibration split.",
            "Biometric identification and social-graph propagation features are intentionally excluded.",
        ]
        timings: dict[str, float] = {}
        media_report = MediaReport(present=False, media_type="none")
        provenance_matches = []
        extracted_segments: list[ExtractedTextSegment] = []

        # ---- 1. Media analysis ----
        if media is not None:
            t0 = time.perf_counter()
            if isinstance(media, (str, Path)):
                safe_path = ensure_safe_path(media)
                data = safe_path.read_bytes()
                fname = media_filename or safe_path.name
            else:
                data = bytes(media)
                fname = media_filename

            expected = media_type if media_type in ("image", "video", "audio") else None
            kind, mime = validate_media_bytes(data, fname, max_bytes=self.settings.max_upload_bytes, expected_kind=expected)  # type: ignore[arg-type]
            media_report.present = True
            media_report.media_type = kind  # type: ignore[assignment]
            media_report.byte_size = len(data)
            media_report.descriptive_metadata["detected_mime"] = mime

            if kind == "image":
                dec = decode_image_safely(data, max_pixels=self.settings.max_image_pixels)
                media_report.sha256 = dec.original_sha256
                media_report.phash = dec.phash
                media_report.width = dec.width
                media_report.height = dec.height
                media_report.descriptive_metadata.update({"exif": dec.exif_summary, "noise_stats_descriptive_only": dec.noise_stats, "dhash": dec.dhash})
                media_report.preprocessing = dec.preprocessing

                provenance_matches = match_media_provenance(
                    self.store, sha256=dec.original_sha256, dhash=dec.dhash, phash=dec.phash, include_fixtures=use_fixtures
                )
                det = self._image_detector
                reason = "injected"
                if det is None:
                    _, det, reason = self.registry.get_active("image_synthesis")
                if det is not None:
                    out = det.predict(dec.rgb, metadata=dec.exif_summary)
                    media_report.tracks.append(
                        TrackSignal(
                            track="synthesis",
                            modality="image",
                            assessment=out.assessment,  # type: ignore[arg-type]
                            status=out.status,  # type: ignore[arg-type]
                            raw_score=out.raw_score,
                            calibrated_probability=out.calibrated_probability,
                            calibration_status=out.calibration_status,
                            coverage=1.0,
                            quality="ok",
                            detail=out.detail,
                            provider=out.provider,
                            warnings=out.warnings,
                        )
                    )
                    modules.append(ModuleState(name="image_synthesis", status=out.status, provider=out.provider, model_revision=out.model_revision, elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=out.detail, warnings=out.warnings))  # type: ignore[arg-type]
                else:
                    media_report.tracks.append(
                        TrackSignal(
                            track="synthesis",
                            modality="image",
                            assessment="inconclusive",
                            status="unavailable",
                            detail=reason,
                            warnings=["detector_weights_unavailable"],
                        )
                    )
                    modules.append(ModuleState(name="image_synthesis", status="unavailable", elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=reason))
                    warnings.append(f"Image synthesis detector unavailable: {reason}")

                # Metadata & noise are explicitly descriptive only
                media_report.tracks.append(
                    TrackSignal(
                        track="metadata",
                        modality="image",
                        assessment="inconclusive",
                        status="completed",
                        coverage=1.0,
                        detail="EXIF and Laplacian residual statistics are descriptive signals only; never treated as proof of manipulation.",
                    )
                )

                # OCR extraction
                if self.enable_ocr:
                    t_ocr = time.perf_counter()
                    ocr_lang = "hin" if language in ("hi", "mr") else "eng"
                    segs, ocr_status, ocr_detail = run_ocr(dec.rgb, lang=ocr_lang)
                    extracted_segments.extend(segs)
                    modules.append(ModuleState(name="ocr", status=ocr_status, provider="tesseract", elapsed_ms=round((time.perf_counter()-t_ocr)*1000, 2), detail=ocr_detail))  # type: ignore[arg-type]

            elif kind == "video":
                vdec = decode_and_sample_video(data, max_duration_sec=self.settings.max_video_sec, max_frames=self.settings.max_video_frames, timeout_sec=self.settings.request_timeout_sec)
                media_report.sha256 = vdec.sha256
                media_report.width = vdec.width
                media_report.height = vdec.height
                media_report.duration_sec = vdec.duration_sec
                media_report.frame_sample_count = len(vdec.frames)
                media_report.face_tracks_detected = vdec.face_tracks_detected
                media_report.descriptive_metadata.update({"codec": vdec.codec, "has_audio": vdec.has_audio, "quality_notes": vdec.quality_notes, "frame_count_est": vdec.frame_count_est})
                media_report.preprocessing = {"sampling": "uniform_plus_shot_change", "max_frames": self.settings.max_video_frames, "pts_preserved": True}
                if vdec.frames:
                    media_report.phash = vdec.frames[0].phash
                    seen_p = set()
                    for fr in vdec.frames:
                        for m in match_media_provenance(self.store, sha256=vdec.sha256, dhash=fr.dhash, phash=fr.phash, include_fixtures=use_fixtures):
                            if m.asset_id not in seen_p:
                                seen_p.add(m.asset_id)
                                provenance_matches.append(m)

                vdet = self._video_detector
                reason = "injected"
                if vdet is None:
                    _, vdet, reason = self.registry.get_active("video_forgery")
                if vdet is not None:
                    out = vdet.predict(
                        [f.rgb for f in vdec.frames],
                        [f.pts_sec for f in vdec.frames],
                        [bool(f.faces) for f in vdec.frames],
                    )
                    tranges = [TimeRange(start_sec=0.0, end_sec=vdec.duration_sec, label=out.assessment, score=out.raw_score)] if vdec.duration_sec > 0 else []
                    media_report.tracks.append(
                        TrackSignal(
                            track="facial_edits",
                            modality="video",
                            assessment="inconclusive" if vdec.face_tracks_detected == 0 else out.assessment,  # type: ignore[arg-type]
                            status=out.status,  # type: ignore[arg-type]
                            raw_score=out.raw_score,
                            calibrated_probability=out.calibrated_probability,
                            calibration_status=out.calibration_status,
                            coverage=round(vdec.face_tracks_detected / max(1, len(vdec.frames)), 3) if vdec.frames else 0.0,
                            quality=",".join(vdec.quality_notes) or "ok",
                            time_ranges=tranges,
                            detail=out.detail,
                            provider=out.provider,
                            warnings=out.warnings + (["no_face_track_detected"] if vdec.face_tracks_detected == 0 else []),
                        )
                    )
                    modules.append(ModuleState(name="video_forgery", status=out.status, provider=out.provider, model_revision=out.model_revision, elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=out.detail, warnings=out.warnings))  # type: ignore[arg-type]
                else:
                    media_report.tracks.append(
                        TrackSignal(
                            track="facial_edits",
                            modality="video",
                            assessment="inconclusive",
                            status="unavailable",
                            coverage=round(vdec.face_tracks_detected / max(1, len(vdec.frames)), 3) if vdec.frames else 0.0,
                            quality=",".join(vdec.quality_notes) or "ok",
                            detail=reason,
                        )
                    )
                    modules.append(ModuleState(name="video_forgery", status="unavailable", elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=reason))
                    warnings.append(f"Video forgery detector unavailable: {reason}")

                # Check audio track inside video
                adec = None
                if vdec.has_audio:
                    try:
                        adec = decode_audio_bytes(data, max_duration_sec=self.settings.max_audio_sec, timeout_sec=self.settings.request_timeout_sec)
                        media_report.sample_rate_hz = adec.sample_rate_hz
                        adet = self._audio_detector
                        areason = "injected"
                        if adet is None:
                            _, adet, areason = self.registry.get_active("audio_spoof")
                        if adet is not None:
                            aout = adet.predict(adec.waveform, adec.sample_rate_hz)
                            media_report.tracks.append(
                                TrackSignal(
                                    track="speech",
                                    modality="audio",
                                    assessment=aout.assessment,  # type: ignore[arg-type]
                                    status=aout.status,  # type: ignore[arg-type]
                                    raw_score=aout.raw_score,
                                    coverage=round(1.0 - adec.silence_ratio, 3),
                                    quality=",".join(adec.quality_notes) or "ok",
                                    time_ranges=[TimeRange(start_sec=s, end_sec=e, label="speech") for s, e in adec.speech_segments[:10]],
                                    detail=aout.detail,
                                    provider=aout.provider,
                                    warnings=aout.warnings,
                                )
                            )
                        else:
                            media_report.tracks.append(TrackSignal(track="speech", modality="audio", assessment="inconclusive", status="unavailable", detail=areason))
                    except Exception as exc:
                        media_report.tracks.append(TrackSignal(track="speech", modality="audio", assessment="inconclusive", status="failed", detail=str(exc)))
                else:
                    media_report.tracks.append(TrackSignal(track="speech", modality="audio", assessment="inconclusive", status="inconclusive", detail="Silent video contains no audio track."))

                av_res = assess_av_alignment_heuristic(adec, vdec.face_tracks_detected / max(1, len(vdec.frames)), True, vdec.has_audio)
                media_report.tracks.append(
                    TrackSignal(
                        track="av_alignment",
                        modality="av",
                        assessment=av_res["assessment"],
                        status=av_res["status"],
                        detail=av_res["detail"],
                    )
                )

            elif kind == "audio":
                adec = decode_audio_bytes(data, max_duration_sec=self.settings.max_audio_sec, timeout_sec=self.settings.request_timeout_sec)
                media_report.sha256 = adec.sha256
                media_report.duration_sec = adec.duration_sec
                media_report.sample_rate_hz = adec.sample_rate_hz
                media_report.descriptive_metadata.update({"silence_ratio": adec.silence_ratio, "clipping_ratio": adec.clipping_ratio, "rms_energy": adec.rms_energy, "quality_notes": adec.quality_notes})
                adet = self._audio_detector
                areason = "injected"
                if adet is None:
                    _, adet, areason = self.registry.get_active("audio_spoof")
                if adet is not None:
                    aout = adet.predict(adec.waveform, adec.sample_rate_hz)
                    media_report.tracks.append(
                        TrackSignal(
                            track="speech",
                            modality="audio",
                            assessment=aout.assessment,  # type: ignore[arg-type]
                            status=aout.status,  # type: ignore[arg-type]
                            raw_score=aout.raw_score,
                            calibrated_probability=aout.calibrated_probability,
                            calibration_status=aout.calibration_status,
                            coverage=round(1.0 - adec.silence_ratio, 3),
                            quality=",".join(adec.quality_notes) or "ok",
                            time_ranges=[TimeRange(start_sec=s, end_sec=e, label="speech") for s, e in adec.speech_segments[:10]],
                            detail=aout.detail,
                            provider=aout.provider,
                            warnings=aout.warnings,
                        )
                    )
                    modules.append(ModuleState(name="audio_spoof", status=aout.status, provider=aout.provider, model_revision=aout.model_revision, elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=aout.detail, warnings=aout.warnings))  # type: ignore[arg-type]
                else:
                    media_report.tracks.append(TrackSignal(track="speech", modality="audio", assessment="inconclusive", status="unavailable", detail=areason))
                    modules.append(ModuleState(name="audio_spoof", status="unavailable", elapsed_ms=round((time.perf_counter()-t0)*1000, 2), detail=areason))
                    warnings.append(f"Audio spoof detector unavailable: {areason}")

                av_res = assess_av_alignment_heuristic(adec, 0.0, False, True)
                media_report.tracks.append(TrackSignal(track="av_alignment", modality="av", assessment=av_res["assessment"], status=av_res["status"], detail=av_res["detail"]))
                if self.enable_asr:
                    asr_segs, asr_status, asr_detail = run_local_asr(data, language=language)
                    extracted_segments.extend(asr_segs)
                    modules.append(ModuleState(name="asr", status=asr_status, detail=asr_detail))  # type: ignore[arg-type]

            media_report.extracted_text = extracted_segments
            media_report.overall_assessment = _compute_overall_media(media_report.tracks)
            timings["media_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # ---- 2. Claim extraction, retrieval, verification ----
        t_txt = time.perf_counter()
        active_caption = caption if caption is not None else claim
        claims: list[ClaimReport] = []
        if claim and claim.strip():
            claims.extend(extract_claims(claim, language_hint=language, as_of=as_of, origin_source="manual"))
        elif caption and caption.strip():
            claims.extend(extract_claims(caption, language_hint=language, as_of=as_of, origin_source="caption"))
        # Also extract claims from OCR/ASR text if no explicit claim was supplied
        for seg in extracted_segments:
            if not claims and len(seg.text.strip()) >= 8:
                claims.extend(
                    extract_claims(
                        seg.text,
                        language_hint=language,
                        as_of=as_of,
                        origin_source="ocr" if seg.source == "ocr" else "asr",
                    )
                )

        # Load active verifier lazily if available
        verifier = self._verifier
        if verifier is None:
            _, verifier, v_reason = self.registry.get_active("entailment")
            if verifier is None and claims:
                modules.append(ModuleState(name="entailment_neural", status="unavailable", detail=v_reason))
        if claims:
            modules.append(ModuleState(name="retrieval_bm25", status="completed", provider=self.retriever.name, detail="Lexical BM25 with as_of cutoff and syndication dedup."))

        all_evidence: list[EvidenceItem] = []
        all_excluded: list[EvidenceItem] = []
        seen_ev_keys: dict[tuple[str, str], EvidenceItem] = {}

        staged_claims: list[tuple[ClaimReport, list[EvidenceItem], Any, str]] = []
        for cl in claims:
            acc, exc = self.retriever.retrieve(
                cl.text,
                as_of=as_of,
                limit=6,
                language=cl.language,
                include_fixtures=use_fixtures,
                extra_passages=evidence,
            )
            local_ev: list[EvidenceItem] = []
            for item in acc:
                key = (item.source_id, item.passage_id)
                if key in seen_ev_keys:
                    local_ev.append(seen_ev_keys[key])
                else:
                    # Ensure globally unique ID across claims
                    item.id = f"ev_{len(all_evidence) + 1}"
                    seen_ev_keys[key] = item
                    all_evidence.append(item)
                    local_ev.append(item)
            for item in exc:
                item.id = f"exc_{len(all_excluded) + 1}"
                all_excluded.append(item)

            ev_verdict, cited_ids, conflict_ids, base_note = verify_claim_against_evidence(
                cl, local_ev, verifier=verifier, as_of=as_of
            )
            cl.evidence_only_verdict = ev_verdict
            cl.verdict = ev_verdict
            cl.evidence_ids = cited_ids
            cl.conflicting_evidence_ids = conflict_ids
            staged_claims.append((cl, local_ev, ev_verdict, base_note))

        # Evaluate real context status before fusion (using evidence-only claim verdicts)
        # so apply_fusion_policy receives accurate context signals instead of a coarse hint.
        prelim_context = evaluate_context(
            media_present=media_report.present,
            caption=active_caption,
            as_of=as_of,
            provenance_matches=provenance_matches,
            claims=claims,
            evidence=all_evidence,
            fusion_policy=policy,
        )

        for cl, local_ev, ev_verdict, base_note in staged_claims:
            decision = evaluate_fusion_decision(
                policy, cl, ev_verdict, media_report.tracks, prelim_context.status
            )
            cl.verdict = decision.verdict
            cl.fusion_policy_applied = policy
            cl.fusion_decision_path = decision.decision_path
            ev_map = {e.id: e for e in local_ev}
            cl.explanation = build_claim_explanation(cl, ev_map, base_note, decision.decision_path)

        timings["verification_ms"] = round((time.perf_counter() - t_txt) * 1000, 2)

        # ---- 3. Context assessment (synchronized with final claim verdicts) ----
        context_report = evaluate_context(
            media_present=media_report.present,
            caption=active_caption,
            as_of=as_of,
            provenance_matches=provenance_matches,
            claims=claims,
            evidence=all_evidence,
            fusion_policy=policy,
        )

        # Build concise summary
        summary_parts = []
        if media_report.present:
            summary_parts.append(f"Media ({media_report.media_type}): {media_report.overall_assessment}.")
        if context_report.status != "not_applicable":
            summary_parts.append(f"Context: {context_report.status}.")
        if claims:
            v_counts = {}
            for c in claims:
                v_counts[c.verdict] = v_counts.get(c.verdict, 0) + 1
            summary_parts.append(f"Claims ({len(claims)}): " + ", ".join(f"{k}={v}" for k, v in sorted(v_counts.items())) + ".")
        timings["total_ms"] = round((time.perf_counter() - t_total) * 1000, 2)

        return AnalysisReport(
            request_id=req_id,
            created_at=utcnow_iso(),
            as_of=as_of,
            provenance_tag="test_corpus" if use_fixtures else provenance_tag,  # type: ignore[arg-type]
            profile=self.settings.profile,
            fusion_policy=policy,
            model_revisions=self.registry.revisions(),
            timings_ms=timings,
            capabilities=self._capabilities(),
            modules=modules,
            limitations=limitations,
            warnings=warnings,
            media=media_report,
            context=context_report,
            claims=claims,
            evidence=all_evidence,
            excluded_evidence=all_excluded,
            summary=" ".join(summary_parts) or "No analyzable input provided.",
        )
