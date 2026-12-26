"""Unit tests for language detection, Unicode preservation, claim decomposition, and schemas."""
from __future__ import annotations

import jsonschema

from veritas.schemas import export_json_schema
from veritas.text.claims import extract_claims
from veritas.text.language import detect_language
from veritas.text.normalize import extract_structured_entities, resolve_time_window


def test_multilingual_detection_and_entities():
    lang_en, _, _ = detect_language("Heavy rainfall caused flooding in Nagpur today")
    lang_hi, _, _ = detect_language("नागपुर में आज बाढ़ नहीं आई है")
    lang_mr, _, _ = detect_language("पुणे मेट्रोचा नवीन टप्पा 2026 मध्ये सुरू झाला आणि १२ स्थानके सुरू झाली")
    lang_hg, _, _ = detect_language("Aaj Nagpur mein bahut barish hui hai video sach hai kya")
    assert lang_en == "en"
    assert lang_hi == "hi"
    assert lang_mr == "mr"
    assert lang_hg == "hi-Latn"

    ent = extract_structured_entities('Rahul Verma said "500 crore subsidy did not happen in Nagpur"', as_of="2026-12-25T12:00:00+05:30")
    assert ent["negated"] is True
    assert ent["locations"] == ["Nagpur"]
    assert ent["quotes"][0]["speaker"] == "Rahul Verma"
    assert any(q["value"] == 500.0 for q in ent["quantities"])


def test_relative_date_resolution():
    unresolved = resolve_time_window("Recorded in Nagpur today", as_of=None)
    assert unresolved["status"] == "unresolved_relative_date"
    resolved = resolve_time_window("Recorded in Nagpur today", as_of="2026-12-25T12:00:00+05:30")
    assert resolved["status"] == "resolved"
    assert resolved["start"].startswith("2026-12-25")


def test_opinion_filtering():
    claims = extract_claims("I think this policy is the worst. Pune metro opened on 20 December 2026.")
    assert len(claims) == 2
    assert claims[0].is_opinion is True
    assert claims[0].verdict == "not_checkable"
    assert claims[1].is_opinion is False


def test_json_schema_validates_report():
    from veritas.engine import Engine
    from veritas.config import Settings
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        eng = Engine(settings=Settings.from_env(data_dir=Path(td), model_dir=Path(td) / "models"))
        eng.ensure_test_corpus_loaded()
        rep = eng.analyze(claim="Pune metro extension opened on 20 December 2026", as_of="2026-12-25T12:00:00Z", use_fixtures=True)
        schema = export_json_schema()
        jsonschema.validate(instance=rep.to_dict(), schema=schema)
