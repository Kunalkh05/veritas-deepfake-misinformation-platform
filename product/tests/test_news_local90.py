"""Regression tests for news/text/retrieval/context audit fixes and local90 news pipeline."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from veritas.config import Settings
from veritas.engine import Engine
from veritas.media.image import compute_dhash, compute_phash, decode_image_safely
from veritas.retrieval.matcher import is_low_entropy_hash, match_media_provenance
from veritas.text.claims import extract_claims
from veritas.text.language import detect_language
from veritas.text.normalize import events_compatible, extract_events
from veritas.verification.context import evaluate_context


def _make_png(color: tuple[int, int, int], *, size: tuple[int, int] = (160, 120), pattern: bool = False) -> bytes:
    img = Image.new("RGB", size, color)
    if pattern:
        d = ImageDraw.Draw(img)
        for x in range(0, size[0], 16):
            d.rectangle([x, 0, x + 7, size[1]], fill=((color[0] + x * 3) % 256, (color[1] + 90) % 256, (color[2] + 40) % 256))
        d.text((12, 42), "NAGPUR 2021", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_flat_image_perceptual_hash_collision_prevented(tmp_path: Path):
    """Audit Bug 1: Distinct solid-color PNGs must NOT collide via dHash/pHash, while exact SHA-256 still matches."""
    assert is_low_entropy_hash("0000000000000000", kind="dhash") is True
    assert is_low_entropy_hash("ffffffffffffffff", kind="dhash") is True
    assert is_low_entropy_hash("8000000000000000", kind="phash") is True
    assert is_low_entropy_hash("0000000000000000", kind="phash") is True
    assert is_low_entropy_hash("a55a3cc39669f00f", kind="dhash") is False
    assert is_low_entropy_hash("a55a3cc39669f00f", kind="phash") is False

    cfg = Settings.from_env(data_dir=tmp_path / "data", model_dir=tmp_path / "models", profile="offline")
    eng = Engine(settings=cfg)
    eng.ensure_test_corpus_loaded()

    orig_bytes = _make_png((20, 140, 80))
    other_bytes = _make_png((60, 110, 160))
    dec_orig = decode_image_safely(orig_bytes)
    dec_other = decode_image_safely(other_bytes)

    # Confirm the raw perceptual hashes themselves are indeed identical/degenerate
    assert dec_orig.dhash == dec_other.dhash
    assert dec_orig.phash == dec_other.phash

    eng.store.upsert_media_provenance(
        asset_id="flat_orig",
        sha256=dec_orig.original_sha256,
        dhash=dec_orig.dhash,
        phash=dec_orig.phash,
        earliest_published_at="2021-09-12T08:00:00Z",
        original_event="flood",
        original_location="Nagpur",
        original_caption="Waterlogging in Nagpur, September 2021",
        is_fixture=True,
    )

    # Unrelated flat color must NOT match perceptually
    false_matches = match_media_provenance(
        eng.store,
        sha256=dec_other.original_sha256,
        dhash=dec_other.dhash,
        phash=dec_other.phash,
        include_fixtures=True,
    )
    assert false_matches == []

    # Exact SHA-256 of the SAME flat image MUST still match
    exact_matches = match_media_provenance(
        eng.store,
        sha256=dec_orig.original_sha256,
        dhash=dec_orig.dhash,
        phash=dec_orig.phash,
        include_fixtures=True,
    )
    assert len(exact_matches) == 1
    assert exact_matches[0].match_type == "exact_sha256"

    # Textured image re-encoded/resized MUST still match perceptually
    tex_orig = _make_png((20, 90, 150), pattern=True)
    tex_small_buf = io.BytesIO()
    with Image.open(io.BytesIO(tex_orig)) as im:
        im.resize((120, 90)).save(tex_small_buf, format="JPEG", quality=75)
    dec_tex_orig = decode_image_safely(tex_orig)
    dec_tex_small = decode_image_safely(tex_small_buf.getvalue())
    assert dec_tex_orig.original_sha256 != dec_tex_small.original_sha256
    assert is_low_entropy_hash(dec_tex_orig.dhash, kind="dhash") is False
    assert is_low_entropy_hash(dec_tex_orig.phash, kind="phash") is False

    eng.store.upsert_media_provenance(
        asset_id="tex_orig",
        sha256=dec_tex_orig.original_sha256,
        dhash=dec_tex_orig.dhash,
        phash=dec_tex_orig.phash,
        earliest_published_at="2021-09-12T08:00:00Z",
        original_event="flood",
        original_location="Nagpur",
        is_fixture=True,
    )
    perc_matches = match_media_provenance(
        eng.store,
        sha256=dec_tex_small.original_sha256,
        dhash=dec_tex_small.dhash,
        phash=dec_tex_small.phash,
        include_fixtures=True,
    )
    assert any(m.asset_id == "tex_orig" and m.match_type in ("perceptual_dhash", "perceptual_phash") for m in perc_matches)


def test_context_what_field_and_rainfall_flood_compatibility(tmp_path: Path):
    """Audit Bug 2: context.py must emit 'what' field and accept rainfall <-> flood compatibility."""
    # Word-boundary guard in extract_events: 'rain' must not match 'train' or 'brain'
    assert "rain" not in extract_events("The train arrived on time after the urban policy update")
    assert "ban" not in extract_events("An urban bank opened in Mumbai")
    assert "rain" in extract_events("Heavy rainfall caused waterlogging in Nagpur")
    assert "flood" in extract_events("Waterlogging hit Nagpur streets")
    assert events_compatible(["rain"], "flood") is True
    assert events_compatible(["flood"], "rain") is True
    assert events_compatible(["protest"], "flood") is False

    cfg = Settings.from_env(data_dir=tmp_path / "data", model_dir=tmp_path / "models", profile="offline")
    eng = Engine(settings=cfg)
    eng.ensure_test_corpus_loaded()
    img = _make_png((20, 90, 150), pattern=True)
    dec = decode_image_safely(img)
    eng.store.upsert_media_provenance(
        asset_id="prov_rain_flood",
        sha256=dec.original_sha256,
        dhash=dec.dhash,
        phash=dec.phash,
        earliest_published_at="2021-09-12T08:00:00Z",
        original_event="flood",
        original_location="Nagpur",
        original_caption="Waterlogging in Nagpur, September 2021",
        is_fixture=True,
    )

    rep_ok = eng.analyze(
        media=img,
        media_filename="rain.png",
        claim="Heavy rainfall in Nagpur on 12 September 2021",
        as_of="2026-12-25T12:00:00Z",
        use_fixtures=True,
    )
    assert rep_ok.context.status == "consistent", rep_ok.context.conflicts
    field_map = {f.field: f for f in rep_ok.context.fields}
    assert set(field_map.keys()) == {"who", "what", "when", "where", "event", "source", "possible_omission"}
    assert field_map["event"].status == "consistent"
    assert field_map["what"].status == "consistent"

    # Genuine unrelated event MUST still flag misleading on both 'event' and 'what'
    rep_bad = eng.analyze(
        media=img,
        media_filename="protest.png",
        claim="Protest rally in Nagpur on 12 September 2021",
        as_of="2026-12-25T12:00:00Z",
        use_fixtures=True,
    )
    assert rep_bad.context.status == "misleading"
    bad_fields = {f.field: f for f in rep_bad.context.fields}
    assert bad_fields["event"].status == "misleading"
    assert bad_fields["what"].status == "misleading"


def test_marathi_short_clause_detection():
    """Audit Bug 3: Short Marathi clause '१२ स्थानके सुरू झाली' must detect as 'mr', not fallback to 'hi'."""
    lang_standalone, conf, notes = detect_language("१२ स्थानके सुरू झाली")
    assert lang_standalone == "mr", (lang_standalone, conf, notes)

    claims = extract_claims("पुणे मेट्रोचा नवीन टप्पा 2026 मध्ये सुरू झाला आणि १२ स्थानके सुरू झाली")
    assert len(claims) == 2
    assert claims[0].language == "mr"
    assert claims[1].language == "mr"

    # Hindi text must remain 'hi'
    lang_hi, _, _ = detect_language("नागपुर में 2026 को कोई बाढ़ नहीं आई थी")
    assert lang_hi == "hi"
    lang_hi_short, _, _ = detect_language("१२ स्टेशन शुरू हुए")
    assert lang_hi_short == "hi"


def test_news_model_aggregation_and_leak_guards():
    """Verify HybridClaimEvidenceNet, passage-stance aggregation, archive unwrapping, and leak guards."""
    import torch
    from torch.utils.data import DataLoader

    from veritas.models.text_verifier import (
        HashingMultilingualTokenizer,
        HybridClaimEvidenceNet,
        STRUCT_FEAT_DIM,
        VERDICT_LABELS,
        aggregate_passage_stances,
        extract_pair_structured_features,
    )
    from veritas.training.train_news import (
        ClaimEvidenceTorchDataset,
        is_factcheck_url,
        parse_averitec_date,
        unwrap_archive_url,
    )

    # Archive unwrapping + fact-check URL filter
    archived_fc = "https://web.archive.org/web/20201101120000/https://www.politifact.com/factchecks/2020/foo/"
    assert unwrap_archive_url(archived_fc) == "https://www.politifact.com/factchecks/2020/foo/"
    assert is_factcheck_url(archived_fc) is True
    assert is_factcheck_url("https://africacheck.org/fact-checks/reports/sample") is True
    assert is_factcheck_url("https://www.cdc.gov/coronavirus/2019-ncov/index.html") is False
    assert parse_averitec_date("25-8-2020") == "2020-08-25T23:59:59Z"
    assert parse_averitec_date("1-1-1920") is None

    # Empty retrieval ALWAYS -> insufficient_evidence
    v_empty, s_empty = aggregate_passage_stances([])
    assert v_empty == "insufficient_evidence" and s_empty["n_families"] == 0.0

    # Duplicate source family counts once; opposing independent families -> conflicting_evidence
    v_sup, _ = aggregate_passage_stances([[0.8, 0.1, 0.1], [0.75, 0.1, 0.15]], source_families=["famA", "famA"])
    assert v_sup == "supported"
    v_ref, _ = aggregate_passage_stances([[0.1, 0.85, 0.05]], source_families=["famB"])
    assert v_ref == "refuted"
    v_conf, _ = aggregate_passage_stances([[0.82, 0.1, 0.08], [0.05, 0.88, 0.07]], source_families=["famA", "famB"])
    assert v_conf == "conflicting_evidence"

    # Structured feature vector dimension & negation polarity
    f_match = extract_pair_structured_features("Flood hit Nagpur today", "Flood hit Nagpur today", retrieval_score=5.0)
    f_neg = extract_pair_structured_features("Flood hit Nagpur", "No flood hit Nagpur", retrieval_score=4.0)
    assert len(f_match) == STRUCT_FEAT_DIM and len(f_neg) == STRUCT_FEAT_DIM
    assert f_match[7] == 0.0  # neg_mismatch
    assert f_neg[7] == 1.0  # neg_mismatch

    # Real Dataset + DataLoader + HybridClaimEvidenceNet forward/backward
    tok = HashingMultilingualTokenizer(vocab_size=256, max_len=24)
    sample_rows = [
        {"claim": "Flood hit Nagpur in 2021", "retrieved": [{"text": "Severe flood hit Nagpur in 2021", "retrieval_score": 4.2}], "label": "supported"},
        {"claim": "No flood hit Nagpur in 2021", "retrieved": [{"text": "Severe flood hit Nagpur in 2021", "retrieval_score": 4.2}], "label": "refuted"},
        {"claim": "Colony opened on Mars", "retrieved": [], "label": "insufficient_evidence"},
        {"claim": "Budget grew 10 percent", "retrieved": [{"text": "Budget grew 10 percent while audit says it fell", "retrieval_score": 3.5}], "label": "conflicting_evidence"},
    ]
    ds = ClaimEvidenceTorchDataset(sample_rows, tok, {k: i for i, k in enumerate(VERDICT_LABELS)})
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    net = HybridClaimEvidenceNet(vocab_size=256, embed_dim=16, hidden_dim=16, struct_dim=STRUCT_FEAT_DIM, num_classes=4)
    c_ids, e_ids, s_feat, y = next(iter(loader))
    logits = net(c_ids, e_ids, s_feat)
    assert logits.shape == (2, 4)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert net.conv3.weight.grad is not None
