"""Input validation, file signature detection, path traversal protection, and safe subprocess execution."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Literal

MediaKind = Literal["image", "video", "audio", "unknown"]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".aac"}


class InputValidationError(ValueError):
    """Raised when uploaded media or input fails safety validation."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_safe_path(user_path: str | Path, allowed_root: Path | None = None) -> Path:
    raw = str(user_path)
    if "\x00" in raw:
        raise InputValidationError("Null byte in path rejected")
    if raw.startswith(("http://", "https://", "file://", "rtsp://", "ftp://", "pipe:")):
        raise InputValidationError("Untrusted URL/protocol rejected for local media reader")
    p = Path(raw).expanduser().resolve()
    if allowed_root is not None and not p.is_relative_to(allowed_root.resolve()):
        raise InputValidationError("Path traversal outside allowed root rejected")
    if not p.is_file():
        raise InputValidationError(f"File not found: {p.name}")
    return p


def sniff_magic(header: bytes) -> tuple[MediaKind, str]:
    """Identify media type strictly from file signature bytes, never filename alone."""
    if len(header) < 4:
        return "unknown", "too_short"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image", "image/jpeg"
    if header[:4] == b"RIFF" and len(header) >= 12:
        sub = header[8:12]
        if sub == b"WEBP":
            return "image", "image/webp"
        if sub == b"WAVE":
            return "audio", "audio/wav"
        if sub == b"AVI ":
            return "video", "video/avi"
    if header.startswith(b"BM"):
        return "image", "image/bmp"
    if header.startswith((b"II*\x00", b"MM\x00*")):
        return "image", "image/tiff"
    if header.startswith(b"GIF87a") or header.startswith(b"GIF89a"):
        return "image", "image/gif"
    if header.startswith(b"fLaC"):
        return "audio", "audio/flac"
    if header.startswith(b"OggS"):
        return "audio", "audio/ogg"
    if header.startswith(b"ID3") or (header[0] == 0xFF and (header[1] & 0xE0) == 0xE0):
        return "audio", "audio/mpeg"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12].lower()
        if brand in (b"m4a ", b"m4b ", b"m4p "):
            return "audio", "audio/mp4"
        return "video", "video/mp4"
    if header.startswith(b"\x1aE\xdf\xa3"):
        return "video", "video/webm"
    return "unknown", "application/octet-stream"


def validate_media_bytes(
    data: bytes,
    filename: str | None = None,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    expected_kind: MediaKind | None = None,
) -> tuple[MediaKind, str]:
    if not data:
        raise InputValidationError("Empty media payload rejected")
    if len(data) > max_bytes:
        raise InputValidationError(f"Media payload exceeds size limit ({len(data)} > {max_bytes} bytes)")
    kind, mime = sniff_magic(data[:64])
    if kind == "unknown":
        raise InputValidationError("Unrecognized or unsupported file signature")
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in IMAGE_EXTS and kind != "image":
            raise InputValidationError(f"Misleading extension {ext} for detected {mime} content")
        if ext in VIDEO_EXTS and kind not in ("video",):
            raise InputValidationError(f"Misleading extension {ext} for detected {mime} content")
        if ext in AUDIO_EXTS and kind not in ("audio",):
            # Allow mp4-branded audio containers only when magic says video/mp4 and caller wants audio?
            if not (ext == ".m4a" and mime == "video/mp4"):
                raise InputValidationError(f"Misleading extension {ext} for detected {mime} content")
        if ext == ".m4a" and mime == "video/mp4":
            kind, mime = "audio", "audio/mp4"
    if expected_kind is not None and kind != expected_kind:
        raise InputValidationError(f"Expected {expected_kind} input, got {kind} ({mime})")
    return kind, mime


def run_safe_subprocess(
    args: list[str],
    *,
    timeout_sec: int = 30,
    max_stdout_bytes: int = 64 * 1024 * 1024,
) -> subprocess.CompletedProcess[bytes]:
    """Run an external local binary with an explicit argument array and bounded time."""
    if not args or not shutil.which(args[0]):
        raise FileNotFoundError(f"Required local tool not found: {args[0] if args else '<empty>'}")
    proc = subprocess.run(
        args,
        shell=False,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if len(proc.stdout) > max_stdout_bytes:
        raise InputValidationError(f"Subprocess output exceeded limit ({len(proc.stdout)} > {max_stdout_bytes})")
    return proc
