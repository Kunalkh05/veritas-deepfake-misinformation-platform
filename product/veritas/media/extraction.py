"""Local OCR (Tesseract with region provenance) and optional local ASR adapter."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from veritas.schemas import ExtractedTextSegment


def run_ocr(image_rgb: np.ndarray, *, lang: str = "eng") -> tuple[list[ExtractedTextSegment], str, str]:
    """Run local Tesseract OCR returning region-provenanced text segments.

    Returns (segments, status, detail).
    """
    if not shutil.which("tesseract"):
        return [], "unavailable", "tesseract binary not found on PATH"
    try:
        import pytesseract
    except ImportError:
        return [], "unavailable", "pytesseract package not installed"

    # Check installed Tesseract language packs honestly
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception:
        available = {"eng"}

    use_lang = lang
    notes = ""
    if lang not in available:
        use_lang = "eng"
        notes = f" (requested lang '{lang}' missing; fell back to 'eng'; install tessdata for Devanagari)"

    pil = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    try:
        data = pytesseract.image_to_data(pil, lang=use_lang, output_type=pytesseract.Output.DICT)
    except Exception as exc:
        return [], "failed", f"OCR failed: {type(exc).__name__}: {exc}"

    segments: list[ExtractedTextSegment] = []
    # Group words by block/line to preserve readable spans with bounding boxes
    lines: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    n = len(data.get("text", []))
    for i in range(n):
        word = str(data["text"][i] or "").strip()
        conf = float(data["conf"][i]) if str(data["conf"][i]) not in ("", "-1") else -1.0
        if not word or conf < 30.0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        lines.setdefault(key, []).append(
            {
                "word": word,
                "conf": conf / 100.0,
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "w": int(data["width"][i]),
                "h": int(data["height"][i]),
            }
        )

    for items in lines.values():
        text = " ".join(w["word"] for w in items)
        x0 = min(w["x"] for w in items)
        y0 = min(w["y"] for w in items)
        x1 = max(w["x"] + w["w"] for w in items)
        y1 = max(w["y"] + w["h"] for w in items)
        avg_conf = sum(w["conf"] for w in items) / len(items)
        segments.append(
            ExtractedTextSegment(
                source="ocr",
                text=text,
                language=use_lang,
                region={"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
                confidence=round(avg_conf, 3),
            )
        )
    status = "completed"
    detail = f"Tesseract ({use_lang}) extracted {len(segments)} text line(s){notes}"
    return segments, status, detail


def run_local_asr(audio_bytes: bytes, *, language: str | None = None) -> tuple[list[ExtractedTextSegment], str, str]:
    """Local ASR adapter using faster-whisper or openai-whisper if provisioned; otherwise honest unavailable."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError:
        return (
            [],
            "unavailable",
            "Local ASR backend (faster-whisper) not installed. Install optional ASR weights or pass manual transcript.",
        )
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            segs, info = model.transcribe(str(Path(tmp.name)), language=language or None)
            out: list[ExtractedTextSegment] = []
            for s in segs:
                txt = s.text.strip()
                if txt:
                    out.append(
                        ExtractedTextSegment(
                            source="asr",
                            text=txt,
                            language=getattr(info, "language", language or "unknown"),
                            start_sec=round(float(s.start), 2),
                            end_sec=round(float(s.end), 2),
                        )
                    )
            return out, "completed", f"faster-whisper tiny transcribed {len(out)} segment(s)"
    except Exception as exc:
        return [], "unavailable", f"ASR model load failed: {type(exc).__name__}: {exc}"
