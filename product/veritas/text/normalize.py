"""Unicode-preserving normalization and extraction of negation, quotes, dates, quantities, and locations."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

# Preserve Devanagari matras, nukta, ZWJ/ZWNJ; normalize only compatibility spaces and NFC.
WS_RE = re.compile(r"[ \t\r\f\v]+")
QUOTE_RE = re.compile(r'["“”\'‘’]([^"“”\'‘’]{3,400})["“”\'‘’]')
NUMBER_UNIT_RE = re.compile(
    r"(?P<num>\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<unit>crore|lakh|million|billion|thousand|percent|%|km|m|mm|cm|kg|g|rs\.?|inr|₹|usd|\$|people|persons|dead|killed|injured|votes|days?|hours?|years?|°c|mm/hr|करोड़|लाख|हजार|लोग|किलोमीटर|प्रतिशत|रुपये|कोटी|लाख|टक्के|लोक)?",
    re.IGNORECASE,
)
ISO_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])\b")
MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
DMY_DATE_RE = re.compile(
    r"\b(0?[1-9]|[12]\d|3[01])\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(20\d{2}|19\d{2})\b",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "none", "without", "denied", "denies", "deny",
    "false", "fake", "debunked", "hoax", "didnt", "didn't", "isnt", "isn't", "wasnt", "wasn't",
    "arent", "aren't", "havent", "haven't", "hasnt", "hasn't", "won't", "wont", "cannot", "can't",
    "नहीं", "नाही", "नाहीत", "ना", "मत", "कभी नहीं", "इनकार", "फर्जी", "खोटे", "nahi", "nahin", "mat", "galat",
}

RELATIVE_TODAY = {"today", "आज", "aaj", "tonight", "this morning", "this afternoon", "this evening"}
RELATIVE_YESTERDAY = {"yesterday", "कल", "काल", "kal"}
RELATIVE_RECENT = {"last week", "last month", "recently", "हाल ही में", "नुकतेच", "पिछले हफ्ते"}

KNOWN_LOCATIONS = {
    "nagpur": "Nagpur", "नागपुर": "Nagpur", "नागपूर": "Nagpur",
    "mumbai": "Mumbai", "मुंबई": "Mumbai",
    "pune": "Pune", "पुणे": "Pune",
    "delhi": "Delhi", "नई दिल्ली": "Delhi", "दिल्ली": "Delhi",
    "new delhi": "Delhi", "india": "India", "भारत": "India",
    "maharashtra": "Maharashtra", "महाराष्ट्र": "Maharashtra",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "बेंगलुरु": "Bengaluru",
    "hyderabad": "Hyderabad", "हैदराबाद": "Hyderabad",
    "kolkata": "Kolkata", "कोलकाता": "Kolkata",
    "chennai": "Chennai", "चेन्नई": "Chennai",
    "patna": "Patna", "पटना": "Patna",
    "lucknow": "Lucknow", "लखनऊ": "Lucknow",
    "jaipur": "Jaipur", "जयपुर": "Jaipur",
    "ahmedabad": "Ahmedabad", "अहमदाबाद": "Ahmedabad",
    "guwahati": "Guwahati", "गुवाहाटी": "Guwahati",
    "kerala": "Kerala", "केरल": "Kerala",
    "assam": "Assam", "असम": "Assam",
    "london": "London", "washington": "Washington", "paris": "Paris", "tokyo": "Tokyo",
}

EVENT_TERMS = {
    "flood": "flood", "floods": "flood", "flooding": "flood", "flooded": "flood",
    "waterlogging": "flood", "waterlogged": "flood", "inundation": "flood",
    "बाढ़": "flood", "पूर": "flood", "baadh": "flood", "जलभराव": "flood",
    "rain": "rain", "rains": "rain", "raining": "rain", "rainfall": "rain",
    "rainstorm": "rain", "downpour": "rain", "monsoon": "rain",
    "बारिश": "rain", "पाऊस": "rain", "baarish": "rain", "barish": "rain",
    "earthquake": "earthquake", "भूकंप": "earthquake",
    "fire": "fire", "fires": "fire", "wildfire": "fire", "blaze": "fire", "आग": "fire",
    "protest": "protest", "protests": "protest", "rally": "protest", "विरोध": "protest", "आंदोलन": "protest", "मोर्चा": "protest",
    "election": "election", "elections": "election", "चुनाव": "election", "निवडणूक": "election", "vote": "election",
    "bridge collapse": "bridge_collapse", "collapse": "collapse", "कोसळला": "collapse", "गिरा": "collapse",
    "cyclone": "cyclone", "चक्रवात": "cyclone",
    "train": "train_incident", "derail": "train_incident", "derailment": "train_incident", "crash": "crash",
    "vaccine": "vaccine", "vaccination": "vaccine", "टीका": "vaccine", "लस": "vaccine",
    "subsidy": "policy", "announced": "announcement", "घोषणा": "announcement", "ban": "ban", "banned": "ban",
    "inflation": "economy", "budget": "economy", "gdp": "economy",
}

EVENT_COMPATIBILITY_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"rain", "flood"}),
)


def events_compatible(claimed_events: list[str] | set[str], observed_event: str | None) -> bool:
    """Return True if observed_event matches or is canonically compatible with any claimed event."""
    if not observed_event:
        return False
    obs = observed_event.strip().lower()
    c_set = {e.strip().lower() for e in claimed_events if e and e.strip()}
    if not obs or not c_set:
        return False
    if obs in c_set:
        return True
    return any(obs in grp and bool(c_set & grp) for grp in EVENT_COMPATIBILITY_GROUPS)


def normalize_unicode(text: str) -> str:
    """NFC-normalize Unicode preserving Devanagari characters, matras, and digits."""
    s = unicodedata.normalize("NFC", text or "")
    # Convert Devanagari digits (०-९) to ASCII digits only in normalized lookup view (preserve original separately)
    return WS_RE.sub(" ", s).strip()


def normalize_digits(text: str) -> str:
    trans = str.maketrans("०१२३४५६७८९", "0123456789")
    return text.translate(trans)


def tokenize_multilingual(text: str) -> list[str]:
    norm = normalize_digits(normalize_unicode(text)).lower()
    # Keep Devanagari combining marks attached to base letters by splitting on punctuation/whitespace only
    return [t for t in re.split(r"[\s.,!?;:\"'“”‘’()\[\]{}<>/\\|—–-]+", norm) if t]


def extract_negation(text: str) -> tuple[bool, list[str]]:
    tokens = tokenize_multilingual(text)
    hits = [t for t in tokens if t in NEGATION_WORDS]
    if "कभी नहीं" in text:
        hits.append("कभी नहीं")
    return bool(hits), sorted(set(hits))


def extract_quotes(text: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in QUOTE_RE.finditer(text):
        before = text[max(0, m.start() - 60) : m.start()].strip()
        speaker_match = re.search(r"([A-Z][\w.]+(?:\s+[A-Z][\w.]+){0,2})\s+(?:said|stated|claimed|tweeted|wrote)\s*[:,]?$", before)
        out.append({"quote": m.group(1), "speaker": speaker_match.group(1) if speaker_match else "unknown"})
    return out


def extract_quantities(text: str) -> list[dict[str, Any]]:
    norm = normalize_digits(normalize_unicode(text))
    # Strip explicit dates (YYYY-MM-DD, DD Month YYYY) so calendar day/month numbers aren't treated as quantities
    stripped = ISO_DATE_RE.sub(" ", norm)
    stripped = DMY_DATE_RE.sub(" ", stripped)
    items: list[dict[str, Any]] = []
    for m in NUMBER_UNIT_RE.finditer(stripped):
        raw_num = m.group("num").replace(",", "")
        unit = (m.group("unit") or "").lower()
        # Skip plain 4-digit years
        if not unit and re.fullmatch(r"(19|20)\d{2}", raw_num):
            continue
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not unit and val < 2:
            continue
        items.append({"raw": m.group(0).strip(), "value": val, "unit": unit or "count"})
    return items


def extract_locations(text: str) -> list[str]:
    norm = normalize_unicode(text)
    low = norm.lower()
    found: list[str] = []
    for k, canonical in KNOWN_LOCATIONS.items():
        if k.isascii():
            if re.search(rf"\b{re.escape(k)}\b", low) and canonical not in found:
                found.append(canonical)
        else:
            if k in norm and canonical not in found:
                found.append(canonical)
    return found


def extract_events(text: str) -> list[str]:
    norm = normalize_unicode(text).lower()
    found: list[str] = []
    for k, canonical in EVENT_TERMS.items():
        if k.isascii():
            matched = bool(re.search(rf"\b{re.escape(k)}\b", norm))
        else:
            matched = k in norm
        if matched and canonical not in found:
            found.append(canonical)
    return found


def extract_people(text: str) -> list[str]:
    """Lightweight proper-name extractor for Latin capitalized multi-word names and quoted speakers."""
    ignore = {
        "The", "This", "That", "Today", "Yesterday", "Breaking", "Video", "Photo", "Image",
        "Watch", "Alert", "News", "India", "Nagpur", "Mumbai", "Pune", "Delhi", "Maharashtra",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    }
    candidates = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", text)
    people: list[str] = []
    for c in candidates:
        parts = c.split()
        if parts[0] in ignore:
            continue
        if c not in people:
            people.append(c)
    return people


def resolve_time_window(text: str, as_of: str | None = None) -> dict[str, str | None]:
    """Resolve explicit dates or relative date expressions anchored strictly to as_of."""
    norm = normalize_digits(normalize_unicode(text))
    low = norm.lower()

    m_iso = ISO_DATE_RE.search(norm)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        day = f"{y:04d}-{mo:02d}-{d:02d}"
        return {"start": f"{day}T00:00:00Z", "end": f"{day}T23:59:59Z", "anchor": "explicit_date", "status": "resolved"}

    m_dmy = DMY_DATE_RE.search(norm)
    if m_dmy:
        d = int(m_dmy.group(1))
        mo = MONTHS[m_dmy.group(2).lower()[:3]]
        y = int(m_dmy.group(3))
        day = f"{y:04d}-{mo:02d}-{d:02d}"
        return {"start": f"{day}T00:00:00Z", "end": f"{day}T23:59:59Z", "anchor": "explicit_date", "status": "resolved"}

    has_today = any((w in low if w.isascii() else w in norm) for w in RELATIVE_TODAY)
    has_yest = any((w in low if w.isascii() else w in norm) for w in RELATIVE_YESTERDAY)
    has_recent = any((w in low if w.isascii() else w in norm) for w in RELATIVE_RECENT)

    if has_today or has_yest or has_recent:
        if not as_of:
            return {
                "start": None,
                "end": None,
                "anchor": "missing_as_of",
                "status": "unresolved_relative_date",
            }
        try:
            ref = datetime.fromisoformat(as_of.replace("Z", "+00:00"))
        except ValueError:
            return {
                "start": None,
                "end": None,
                "anchor": "invalid_as_of",
                "status": "unresolved_relative_date",
            }
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        if has_today:
            dstr = ref.date().isoformat()
            tz = ref.isoformat()[-6:] if ref.utcoffset() else "Z"
            return {"start": f"{dstr}T00:00:00{tz}", "end": f"{dstr}T23:59:59{tz}", "anchor": as_of, "status": "resolved"}
        if has_yest:
            dstr = (ref.date() - timedelta(days=1)).isoformat()
            tz = ref.isoformat()[-6:] if ref.utcoffset() else "Z"
            return {"start": f"{dstr}T00:00:00{tz}", "end": f"{dstr}T23:59:59{tz}", "anchor": as_of, "status": "resolved"}
        start_d = (ref.date() - timedelta(days=7)).isoformat()
        end_d = ref.date().isoformat()
        return {"start": f"{start_d}T00:00:00Z", "end": f"{end_d}T23:59:59Z", "anchor": as_of, "status": "resolved_approximate"}

    m_year = YEAR_RE.search(norm)
    if m_year:
        y = int(m_year.group(1))
        return {"start": f"{y:04d}-01-01T00:00:00Z", "end": f"{y:04d}-12-31T23:59:59Z", "anchor": "explicit_year", "status": "resolved_year"}

    return {"start": None, "end": None, "anchor": None, "status": "no_date_expression"}


def extract_structured_entities(text: str, as_of: str | None = None) -> dict[str, Any]:
    negated, neg_terms = extract_negation(text)
    return {
        "negated": negated,
        "negation_terms": neg_terms,
        "quotes": extract_quotes(text),
        "quantities": extract_quantities(text),
        "locations": extract_locations(text),
        "events": extract_events(text),
        "people": extract_people(text),
        "time_window": resolve_time_window(text, as_of=as_of),
    }
