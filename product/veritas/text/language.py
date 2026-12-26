"""Language identification for English, Hindi, Marathi, and Hinglish (code-mixed)."""
from __future__ import annotations

import re

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")

MARATHI_MARKERS = {
    "आहे", "नाही", "आणि", "मध्ये", "होते", "झाले", "करण्यात", "यांनी", "म्हणाले", "येथे",
    "त्या", "पुणे", "नागपूर", "मुंबई", "महाराष्ट्र", "आज", "काल", "नाहीत", "केले", "असून",
    "आल्याचे", "घोषणा", "पाऊस", "पूर",
}
HINDI_MARKERS = {
    "है", "हैं", "नहीं", "और", "में", "था", "थे", "हुआ", "किया", "ने", "को", "से", "पर",
    "यह", "वह", "कहा", "आज", "कल", "भारत", "दिल्ली", "बारिश", "बाढ़", "सरकार", "का", "की", "के",
}
HINGLISH_MARKERS = {
    "hai", "nahi", "nahin", "kya", "aaj", "kal", "mein", "aur", "tha", "hui", "hua",
    "baarish", "barish", "baadh", "sarkar", "video", "photo", "sach", "jhoot", "yaar",
    "bhai", "dekho", "abhi", "karo", "huaa", "wala", "wali", "lekin", "kyunki", "bhi",
    "yeh", "ye", "par", "se", "ka", "ki", "ke",
}
SUPPORTED_LANGUAGES = {"en", "hi", "mr", "hi-Latn", "en-hi"}


def detect_language(text: str, hint: str | None = None) -> tuple[str, float, list[str]]:
    """Return (iso_tag, confidence, coverage_notes)."""
    notes: list[str] = []
    if hint and hint.strip():
        h = hint.strip()
        if h in ("hinglish", "hi-latn", "hi-Latn"):
            return "hi-Latn", 1.0, ["language_hint_applied"]
        if h.lower() in ("en", "hi", "mr"):
            return h.lower(), 1.0, ["language_hint_applied"]
        notes.append(f"unrecognized_or_limited_hint:{h}")

    dev_count = len(DEVANAGARI_RE.findall(text))
    lat_count = len(LATIN_RE.findall(text))
    total = dev_count + lat_count
    if total == 0:
        return "unknown", 0.0, ["no_alphabetic_characters"]

    tokens_lower = set(re.findall(r"[^\s.,!?;:\"'()\[\]{}]+", text.lower()))
    if dev_count > 0:
        mr_hits = len(tokens_lower & MARATHI_MARKERS)
        hi_hits = len(tokens_lower & HINDI_MARKERS)
        if lat_count / total > 0.2:
            notes.append("devanagari_latin_code_mix")
        if mr_hits > hi_hits:
            return "mr", min(0.95, 0.6 + 0.1 * mr_hits), notes + ["devanagari_marathi_markers"]
        if hi_hits > 0:
            return "hi", min(0.95, 0.6 + 0.1 * hi_hits), notes + ["devanagari_hindi_markers"]
        # Check Marathi-specific Devanagari letters (ळ, ऱ)
        if "ळ" in text or "ऱ" in text:
            return "mr", 0.72, notes + ["marathi_specific_grapheme"]
        return "hi", 0.55, notes + ["devanagari_default_hi_ambiguous_with_mr"]

    # Latin script: distinguish English vs Hinglish
    hinglish_hits = len(tokens_lower & HINGLISH_MARKERS)
    if hinglish_hits >= 2:
        return "hi-Latn", min(0.92, 0.55 + 0.08 * hinglish_hits), notes + ["hinglish_romanized_markers"]
    return "en", 0.78, notes + ["latin_script_default_en"]
