"""Safe video validation, deterministic+shot-change frame sampling, PTS preservation, and face tracking."""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from veritas.media.image import compute_dhash, compute_phash
from veritas.media.safety import InputValidationError, run_safe_subprocess, sha256_bytes


@dataclass
class SampledFrame:
    index: int
    pts_sec: float
    rgb: np.ndarray
    dhash: str
    phash: str
    faces: list[dict[str, int]] = field(default_factory=list)
    blur_score: float = 0.0
    reason: str = "uniform"


@dataclass
class DecodedVideo:
    sha256: str
    byte_size: int
    duration_sec: float
    width: int
    height: int
    has_video: bool
    has_audio: bool
    codec: str
    frame_count_est: int
    frames: list[SampledFrame] = field(default_factory=list)
    face_tracks_detected: int = 0
    quality_notes: list[str] = field(default_factory=list)


def probe_video(path: Path, timeout_sec: int = 20) -> dict[str, Any]:
    proc = run_safe_subprocess(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout_sec=timeout_sec,
    )
    if proc.returncode != 0:
        raise InputValidationError(f"ffprobe rejected video: {proc.stderr.decode('utf-8', errors='replace')[:200]}")
    return json.loads(proc.stdout.decode("utf-8"))


def _detect_faces_cv2(rgb: np.ndarray) -> list[dict[str, int]]:
    try:
        import cv2
    except ImportError:
        return []
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(32, 32))
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for (x, y, w, h) in boxes]


def _laplacian_var(rgb: np.ndarray) -> float:
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return float(np.var(lap))


def decode_and_sample_video(
    data: bytes,
    *,
    max_duration_sec: float = 60.0,
    max_frames: int = 12,
    timeout_sec: int = 30,
) -> DecodedVideo:
    """Validate streams via ffprobe and sample deterministic spread + shot changes preserving PTS."""
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        tmp_path = Path(tmp.name)
        meta = probe_video(tmp_path, timeout_sec=timeout_sec)
        streams = meta.get("streams", [])
        fmt = meta.get("format", {})
        if len(streams) > 8:
            raise InputValidationError(f"Excessive stream count ({len(streams)} > 8)")
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        has_video = bool(v_streams)
        has_audio = bool(a_streams)
        if not has_video:
            raise InputValidationError("Video file contains no video stream")
        vs = v_streams[0]
        duration = float(fmt.get("duration") or vs.get("duration") or 0.0)
        if duration > max_duration_sec:
            raise InputValidationError(f"Video duration exceeds limit ({duration:.1f}s > {max_duration_sec:.1f}s)")
        width = int(vs.get("width") or 0)
        height = int(vs.get("height") or 0)
        if width <= 0 or height <= 0:
            raise InputValidationError("Invalid video frame dimensions")
        codec = str(vs.get("codec_name") or "unknown")
        nb_frames = int(vs.get("nb_frames") or 0)

        quality_notes: list[str] = []
        if duration < 0.8:
            quality_notes.append("very_short_clip")
        if not has_audio:
            quality_notes.append("silent_video_no_audio_stream")

        # Extract deterministic uniform frames using OpenCV (preserves real timestamps via CAP_PROP_POS_MSEC)
        frames: list[SampledFrame] = []
        try:
            import cv2

            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                raise InputValidationError("OpenCV failed to open video stream")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
            if nb_frames == 0:
                nb_frames = total
            if total > 0:
                count = min(max_frames, total)
                indices = sorted(set(int(round(i)) for i in np.linspace(0, max(0, total - 1), count)))
            else:
                indices = list(range(min(max_frames, max(1, int(max(1.0, duration) * 2)))))
            prev_hist: np.ndarray | None = None
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                pts_sec = pts_ms / 1000.0 if pts_ms > 0 else idx / fps
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb, mode="RGB")
                reason = "uniform"
                hist = cv2.calcHist([cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], [0], None, [16], [0, 180])
                cv2.normalize(hist, hist)
                if prev_hist is not None:
                    diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    if diff > 0.45:
                        reason = "shot_change"
                prev_hist = hist
                faces = _detect_faces_cv2(rgb)
                frames.append(
                    SampledFrame(
                        index=idx,
                        pts_sec=round(pts_sec, 4),
                        rgb=rgb,
                        dhash=compute_dhash(pil),
                        phash=compute_phash(pil),
                        faces=faces,
                        blur_score=round(_laplacian_var(rgb), 2),
                        reason=reason,
                    )
                )
            cap.release()
        except InputValidationError:
            raise
        except Exception as exc:
            quality_notes.append(f"cv2_decode_fallback:{type(exc).__name__}")

    face_count = sum(1 for f in frames if f.faces)
    if frames and face_count == 0:
        quality_notes.append("no_faces_detected")
    elif frames and face_count < len(frames):
        quality_notes.append(f"partial_face_coverage_{face_count}_of_{len(frames)}")

    return DecodedVideo(
        sha256=sha256_bytes(data),
        byte_size=len(data),
        duration_sec=round(duration, 4),
        width=width,
        height=height,
        has_video=has_video,
        has_audio=has_audio,
        codec=codec,
        frame_count_est=nb_frames,
        frames=frames,
        face_tracks_detected=face_count,
        quality_notes=quality_notes,
    )
