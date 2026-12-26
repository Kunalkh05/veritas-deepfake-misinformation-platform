"""Safe audio decoding via bounded ffmpeg subprocess, VAD/clipping/silence metrics, and AV alignment notes."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from veritas.media.safety import InputValidationError, run_safe_subprocess, sha256_bytes


@dataclass
class DecodedAudio:
    sha256: str
    byte_size: int
    waveform: np.ndarray
    sample_rate_hz: int
    duration_sec: float
    silence_ratio: float
    clipping_ratio: float
    rms_energy: float
    speech_segments: list[tuple[float, float]] = field(default_factory=list)
    quality_notes: list[str] = field(default_factory=list)


def decode_audio_bytes(
    data: bytes,
    *,
    sample_rate_hz: int = 16000,
    max_duration_sec: float = 120.0,
    timeout_sec: int = 30,
) -> DecodedAudio:
    """Decode audio (or audio track of a video) into mono float32 PCM via safe ffmpeg argument array."""
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        proc = run_safe_subprocess(
            [
                "ffmpeg",
                "-v", "error",
                "-i", str(Path(tmp.name)),
                "-t", str(max_duration_sec),
                "-vn",
                "-ac", "1",
                "-ar", str(sample_rate_hz),
                "-f", "f32le",
                "pipe:1",
            ],
            timeout_sec=timeout_sec,
            max_stdout_bytes=int(max_duration_sec * sample_rate_hz * 4) + 1024 * 1024,
        )
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace")[:200]
        raise InputValidationError(f"Audio decode failed or no audio stream: {stderr}")

    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    duration = float(wav.size) / float(sample_rate_hz)
    rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
    clipping = float(np.mean(np.abs(wav) >= 0.99)) if wav.size else 0.0

    # Simple energy-based speech activity segmentation (200 ms windows)
    win = int(sample_rate_hz * 0.2)
    segments: list[tuple[float, float]] = []
    silent_wins = 0
    total_wins = max(1, wav.size // win)
    cur_start: float | None = None
    for i in range(total_wins):
        chunk = wav[i * win : (i + 1) * win]
        e = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
        t0 = round(i * 0.2, 2)
        if e < 0.01:
            silent_wins += 1
            if cur_start is not None:
                segments.append((cur_start, t0))
                cur_start = None
        else:
            if cur_start is None:
                cur_start = t0
    if cur_start is not None:
        segments.append((cur_start, round(duration, 2)))
    silence_ratio = float(silent_wins) / float(total_wins)

    notes: list[str] = []
    if silence_ratio > 0.9:
        notes.append("mostly_silent_audio")
    if clipping > 0.02:
        notes.append("audio_clipping_detected")
    if duration < 0.5:
        notes.append("very_short_audio")

    return DecodedAudio(
        sha256=sha256_bytes(data),
        byte_size=len(data),
        waveform=wav,
        sample_rate_hz=sample_rate_hz,
        duration_sec=round(duration, 4),
        silence_ratio=round(silence_ratio, 4),
        clipping_ratio=round(clipping, 4),
        rms_energy=round(rms, 5),
        speech_segments=segments,
        quality_notes=notes,
    )


def assess_av_alignment_heuristic(
    audio: DecodedAudio | None,
    face_coverage: float,
    has_video: bool,
    has_audio: bool,
) -> dict[str, Any]:
    """Conservative AV alignment status: authentic dubbing/latency can cause disagreement (X02/N27/P02)."""
    if not has_video:
        return {"assessment": "inconclusive", "status": "unsupported", "detail": "Audio-only input has no visual mouth track."}
    if not has_audio or audio is None:
        return {"assessment": "inconclusive", "status": "inconclusive", "detail": "Silent video has no audio stream for AV alignment."}
    if face_coverage <= 0.0:
        return {"assessment": "inconclusive", "status": "inconclusive", "detail": "No face tracks detected; mouth-to-speech alignment cannot run."}
    if audio.silence_ratio > 0.9:
        return {"assessment": "inconclusive", "status": "inconclusive", "detail": "Audio is mostly silent; AV alignment inconclusive."}
    return {
        "assessment": "inconclusive",
        "status": "unavailable",
        "detail": (
            "Face and speech segments present, but no trained lip-sync anomaly checkpoint is loaded. "
            "Sync disagreement alone never proves synthetic voice because authentic dubbing or encoding latency creates lag (N27/P02)."
        ),
    }
