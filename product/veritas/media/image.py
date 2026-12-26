"""Safe image decoding, EXIF orientation, perceptual hashing (dHash/pHash), and descriptive metadata."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from veritas.media.safety import InputValidationError, sha256_bytes


@dataclass
class DecodedImage:
    rgb: np.ndarray
    original_sha256: str
    dhash: str
    phash: str
    width: int
    height: int
    format: str
    byte_size: int
    exif_summary: dict[str, Any] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    noise_stats: dict[str, float] = field(default_factory=dict)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def compute_phash(img: Image.Image, hash_size: int = 8) -> str:
    """Discrete cosine transform perceptual hash using numpy FFT/DCT approximation."""
    from scipy.fft import dct

    gray = img.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    coeffs = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    top = coeffs[:hash_size, :hash_size].flatten()
    med = float(np.median(top[1:]))
    bits = "".join("1" if v > med else "0" for v in top)
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_hex(a: str, b: str) -> int:
    if len(a) != len(b):
        return 64
    return (int(a, 16) ^ int(b, 16)).bit_count()


def decode_image_safely(data: bytes, *, max_pixels: int = 16_000_000) -> DecodedImage:
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as raw:
            fmt = str(raw.format or "UNKNOWN")
            if raw.width * raw.height > max_pixels:
                raise InputValidationError(f"Image pixel count exceeds limit ({raw.width * raw.height} > {max_pixels})")
            exif_summary: dict[str, Any] = {"format": fmt, "mode": raw.mode}
            try:
                exif = raw.getexif()
                if exif:
                    if 271 in exif:
                        exif_summary["make"] = str(exif[271])[:64]
                    if 272 in exif:
                        exif_summary["model"] = str(exif[272])[:64]
                    if 305 in exif:
                        exif_summary["software"] = str(exif[305])[:80]
                    if 306 in exif:
                        exif_summary["datetime"] = str(exif[306])[:40]
                    if 274 in exif:
                        exif_summary["orientation"] = int(exif[274])
            except Exception:
                pass
            oriented = ImageOps.exif_transpose(raw)
            rgb_img = oriented.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise InputValidationError("Corrupted or unreadable image file") from exc
    except Image.DecompressionBombError as exc:
        raise InputValidationError("Image decompression limit exceeded") from exc

    # Descriptive high-pass noise residual stats ONLY (never used alone as a detector verdict)
    gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
        noise_stats = {
            "laplacian_var": round(float(np.var(lap)), 3),
            "laplacian_abs_mean": round(float(np.mean(np.abs(lap))), 3),
            "note": 0.0,  # descriptive only
        }
    else:
        noise_stats = {"laplacian_var": 0.0, "laplacian_abs_mean": 0.0}

    return DecodedImage(
        rgb=arr,
        original_sha256=sha256_bytes(data),
        dhash=compute_dhash(rgb_img),
        phash=compute_phash(rgb_img),
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        format=fmt,
        byte_size=len(data),
        exif_summary=exif_summary,
        preprocessing={"exif_oriented": True, "original_bytes_preserved": True, "color_space": "RGB"},
        noise_stats=noise_stats,
    )
