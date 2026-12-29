"""Regression tests for December 2026 audit bugs, 5-policy comparison, registry profiles, and CLI commands."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from veritas.cli import main as cli_main
from veritas.config import Settings
from veritas.contracts import DetectorOutput
from veritas.engine import Engine
from veritas.media.image import decode_image_safely
from veritas.registry import AssetManifest, ModelRegistry
from veritas.schemas import ClaimReport, TrackSignal
from veritas.training.benchmark import compare_fusion_policies, evaluate_predictions_jsonl
from veritas.verification.fusion import (
    ALL_FUSION_POLICIES,
    apply_fusion_policy,
    classify_manipulation_polarity,
    evaluate_fusion_decision,
    fit_oof_policy_router,
)


def _make_png(color: tuple[int, int, int] = (45, 95, 165), size: tuple[int, int] = (96, 96)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _StubImageDetector:
    def __init__(self, score: float, assessment: str | None = None):
        self.name = "stub_det"
        self.revision = "r1"
        self.score = score
        self.assessment = assessment or ("manipulation_indicated" if score >= 0.5 else "no_signal_detected")

    def predict(self, image_rgb, metadata=None):
        return DetectorOutput(
            assessment=self.assessment,
            status="completed",
            raw_score=self.score,
            provider=self.name,
            model_revision=self.revision,
        )


def _manip_track(score: float = 0.9, assessment: str = "manipulation_indicated") -> TrackSignal:
    return TrackSignal(
        track="synthesis",
        modality="image",
        assessment=assessment,  # type: ignore[arg-type]
        status="completed",
        raw_score=score,
    )


def _metadata_track() -> TrackSignal:
    return TrackSignal(
        track="metadata",
        modality="image",
        assessment="inconclusive",
        status="completed",
        detail="EXIF and Laplacian residual statistics are descriptive signals only.",
    )


def _fresh_engine(tmp_path: Path, **kwargs) -> Engine:
    cfg = Settings.from_env(data_dir=tmp_path / "data", model_dir=tmp_path / "models", profile="offline")
    eng = Engine(settings=cfg, **kwargs)
    eng.ensure_test_corpus_loaded()
    return eng


# ---------------------------------------------------------------------------
# Audit Bug (1): Negation & 'ai' substring misfire
# ---------------------------------------------------------------------------
def test_ai_substring_does_not_misfire():
    # None of these contain the standalone word 'ai' or manipulation terms.
    for text in (
        "Heavy rain hit the plains again",
        "The claim said details remain unclear",
        "A main train line paid fair wages",
    ):
        assert classify_manipulation_polarity(text) == "unclear", text

    # With 'real' + substring-laden words, polarity must reflect 'real', NOT 'ai'.
    assert classify_manipulation_polarity("The claim said the rain video is real") == "asserts_authentic"

    # Under relevance_only with manipulation detector firing, ambiguous text containing only
    # 'ai' substrings must NOT falsely return 'supported' as if affirming an AI claim.
    claim = ClaimReport(
        id="c1",
        text="The rain claim said details remain unclear",
        is_manipulation_claim=True,
    )
    verdict, path = apply_fusion_policy(
        "relevance_only",
        claim,
        "insufficient_evidence",
        [_manip_track(0.88), _metadata_track()],
        "insufficient_evidence",
    )
    assert verdict != "supported"
    assert not any("forensic_confirms_manipulation_assertion" in p for p in path)


def test_negation_flips_manipulation_polarity():
    for text in (
        "This image is not AI-generated",
        "This video is not a deepfake",
        "This photo is not synthetic",
        "This clip is not manipulated",
        "This recording is not fake or edited",
        "यह फोटो एआई नहीं है",
        "हा व्हिडिओ बनावट नाही",
    ):
        assert classify_manipulation_polarity(text) == "asserts_authentic", text
        claim = ClaimReport(id="c_neg", text=text, is_manipulation_claim=True)
        verdict, path = apply_fusion_policy(
            "relevance_only",
            claim,
            "insufficient_evidence",
            [_manip_track(0.92), _metadata_track()],
            "insufficient_evidence",
        )
        assert verdict == "refuted", (text, verdict, path)

    for text in (
        "This photo is not authentic",
        "This video is not real",
        "This image is a synthetic AI-generated fake photo",
        "This video is not genuine, it is a deepfake",
        "No doubt this video is fake",
    ):
        assert classify_manipulation_polarity(text) == "asserts_manipulation", text
        claim = ClaimReport(id="c_aff", text=text, is_manipulation_claim=True)
        verdict, _ = apply_fusion_policy(
            "relevance_only",
            claim,
            "insufficient_evidence",
            [_manip_track(0.92), _metadata_track()],
            "insufficient_evidence",
        )
        assert verdict == "supported", (text, verdict)


def test_disclosed_illustration_preserves_supported_event():
    claim = ClaimReport(
        id="c_ill",
        text="Disclosed synthetic illustration: Pune metro opened on 20 December 2026",
        is_manipulation_claim=True,
    )
    for pol in ("evidence_only", "relevance_only", "relevance_gated", "combined", "unresolved_only"):
        verdict, _ = apply_fusion_policy(pol, claim, "supported", [_manip_track(0.95)], "insufficient_evidence")
        assert verdict == "supported", pol


# ---------------------------------------------------------------------------
# Audit Bug (2): Metadata track inconclusive must not trigger abstention
# ---------------------------------------------------------------------------
def test_metadata_inconclusive_does_not_cause_false_abstention():
    claim = ClaimReport(
        id="c_meta",
        text="This image is a synthetic fake photo",
        is_manipulation_claim=True,
    )
    clean_det = _manip_track(score=0.12, assessment="no_signal_detected")
    for pol in ("relevance_only", "relevance_gated", "combined"):
        verdict, path = apply_fusion_policy(
            pol,
            claim,
            "insufficient_evidence",
            [clean_det, _metadata_track()],
            "insufficient_evidence",
        )
        assert "gate_abstain:inconclusive_media_quality" not in path, (pol, path)
        assert "forensic_no_signal_detected" in path, (pol, path)
        assert verdict == "insufficient_evidence"

    # When the COMPLETED forensic track itself is inconclusive (e.g. missing face track),
    # abstention MUST still happen.
    inconc_det = TrackSignal(
        track="facial_edits",
        modality="video",
        assessment="inconclusive",
        status="completed",
        raw_score=0.2,
    )
    verdict2, path2 = apply_fusion_policy(
        "relevance_only",
        claim,
        "insufficient_evidence",
        [inconc_det],
        "insufficient_evidence",
    )
    assert "gate_abstain:inconclusive_media_quality" in path2
    assert verdict2 == "insufficient_evidence"


# ---------------------------------------------------------------------------
# Audit Bug (3): Real context_status wiring & news event protection
# ---------------------------------------------------------------------------
def test_engine_wires_real_context_status_not_coarse_hint(tmp_path: Path):
    eng = _fresh_engine(tmp_path, image_detector=_StubImageDetector(0.20), enable_ocr=False)
    img = _make_png((90, 90, 180))
    dec = decode_image_safely(img)
    eng.store.upsert_media_provenance(
        asset_id="prov_consistent",
        sha256=dec.original_sha256,
        dhash=dec.dhash,
        phash=dec.phash,
        earliest_published_at="2021-09-12T08:00:00Z",
        original_location="Nagpur",
        original_event="flood",
        is_fixture=True,
    )
    r_ok = eng.analyze(
        media=img,
        media_filename="a.png",
        claim="Flood in Nagpur on 12 September 2021",
        as_of="2026-12-25T12:00:00Z",
        use_fixtures=True,
    )
    assert r_ok.fusion_policy == "evidence_only"
    assert r_ok.context.status == "consistent"
    assert "context_status=consistent" in r_ok.claims[0].fusion_decision_path
    assert "context_mismatch_flagged" not in r_ok.claims[0].fusion_decision_path

    r_mis = eng.analyze(
        media=img,
        media_filename="a.png",
        claim="Flood in Mumbai today",
        as_of="2026-12-25T12:00:00Z",
        use_fixtures=True,
    )
    assert r_mis.context.status == "misleading"
    assert "context_status=misleading" in r_mis.claims[0].fusion_decision_path
    assert "context_mismatch_flagged" in r_mis.claims[0].fusion_decision_path


def test_detectors_alone_cannot_refute_news_events(tmp_path: Path):
    img = _make_png()
    for pol in ("evidence_only", "unresolved_only", "relevance_only", "combined"):
        for score in (0.0, 0.5, 0.99):
            eng = _fresh_engine(tmp_path, image_detector=_StubImageDetector(score), enable_ocr=False)
            rep = eng.analyze(
                media=img,
                media_filename="ev.png",
                claim="Pune metro line extension opened for passengers on 20 December 2026",
                as_of="2026-12-25T12:00:00Z",
                fusion_policy=pol,
                use_fixtures=True,
            )
            assert rep.claims[0].verdict == "supported", (pol, score, rep.claims[0].fusion_decision_path)


# ---------------------------------------------------------------------------
# All 5 comparable offline policies + shared downstream rule + OOF helper
# ---------------------------------------------------------------------------
def test_five_policies_share_downstream_rule_and_compare():
    tracks_manip = [_manip_track(0.91), _metadata_track()]
    records = [
        # News event claim where evidence is right and detector fires falsely
        {
            "id": "e1",
            "group_id": "g1",
            "claim_text": "Pune metro opened on 20 December 2026",
            "is_manipulation_claim": False,
            "evidence_verdict": "supported",
            "gold_verdict": "supported",
            "media_tracks": tracks_manip,
            "context_status": "consistent",
        },
        # Manipulation claim where evidence is unresolved and detector is right
        {
            "id": "e2",
            "group_id": "g2",
            "claim_text": "This photo is a fake AI-generated image",
            "is_manipulation_claim": True,
            "evidence_verdict": "insufficient_evidence",
            "gold_verdict": "supported",
            "media_tracks": tracks_manip,
            "context_status": "misleading",
        },
        # Negated manipulation claim where evidence is unresolved and detector fires
        {
            "id": "e3",
            "group_id": "g3",
            "claim_text": "This photo is not AI-generated",
            "is_manipulation_claim": True,
            "evidence_verdict": "insufficient_evidence",
            "gold_verdict": "refuted",
            "media_tracks": tracks_manip,
            "context_status": "insufficient_evidence",
        },
        # Unresolved news event claim (NOT a manipulation claim) with false-alarm detector
        {
            "id": "e4",
            "group_id": "g4",
            "claim_text": "A flood occurred in Nagpur on 25 December 2026",
            "is_manipulation_claim": False,
            "evidence_verdict": "insufficient_evidence",
            "gold_verdict": "insufficient_evidence",
            "media_tracks": tracks_manip,
            "context_status": "misleading",
        },
    ]

    # Shared downstream rule check: whenever the gate opens on e2, all opening policies agree.
    e2_claim = ClaimReport(id="e2", text=records[1]["claim_text"], is_manipulation_claim=True)
    open_verdicts = {
        pol: evaluate_fusion_decision(pol, e2_claim, "insufficient_evidence", tracks_manip, "misleading").verdict
        for pol in ("always_available", "unresolved_only", "relevance_only", "combined")
    }
    assert set(open_verdicts.values()) == {"supported"}

    res = compare_fusion_policies(records, policies=ALL_FUSION_POLICIES, include_oof_router=True, n_boot=100)
    assert res["status"] == "completed"
    assert set(res["policies"].keys()) == set(ALL_FUSION_POLICIES)
    assert res["policies"]["evidence_only"]["accuracy"] == 0.5
    assert res["policies"]["always_available"]["harmful_overrides"] == 2
    assert res["policies"]["unresolved_only"]["harmful_overrides"] == 1
    assert res["policies"]["relevance_only"]["accuracy"] == 1.0
    assert res["policies"]["combined"]["accuracy"] == 1.0
    assert res["policies"]["combined"]["review_burden_rate"] == 0.5
    # Too few samples for OOF router -> honest refusal
    assert res["oof_learned_router"]["status"] == "insufficient_real_labels"
    assert res["oof_learned_router"]["fitted"] is False


def test_oof_policy_router_fits_when_sufficient_grouped_data():
    rows = []
    for i in range(40):
        is_manip = (i % 2 == 0)
        claim = ClaimReport(
            id=f"r{i}",
            text="This photo is fake" if is_manip else "City opened new bridge",
            is_manipulation_claim=is_manip,
        )
        rows.append(
            {
                "claim": claim,
                "evidence_verdict": "insufficient_evidence" if is_manip else "supported",
                "gold_verdict": "supported",
                "media_tracks": [_manip_track(0.9)],
                "context_status": "insufficient_evidence",
                "group_id": f"grp_{i // 4}",
            }
        )
    out = fit_oof_policy_router(rows, n_folds=4, min_samples=30, min_groups=5)
    assert out["status"] == "completed"
    assert out["fitted"] is True
    assert len(out["oof_predictions"]) == 40
    assert out["oof_accuracy"] >= out["evidence_only_accuracy"]


def test_evaluate_predictions_jsonl_keeps_abstain_and_error(tmp_path: Path):
    manifest = tmp_path / "manifest.jsonl"
    preds = tmp_path / "news-17.jsonl"
    rows = [
        {"id": "n1", "task": "news", "label": "supported", "split": "test", "sha256": "a" * 64},
        {"id": "n2", "task": "news", "label": "refuted", "split": "test", "sha256": "b" * 64},
        {"id": "n3", "task": "news", "label": "insufficient_evidence", "split": "test", "sha256": "c" * 64},
        {"id": "n4", "task": "news", "label": "conflicting_evidence", "split": "test", "sha256": "d" * 64},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    p_rows = [
        {"id": "n1", "input_sha256": "a" * 64, "model_id": "m1", "seed": 17, "prediction": "supported", "evidence_ids": ["e1"]},
        {"id": "n2", "input_sha256": "b" * 64, "model_id": "m1", "seed": 17, "prediction": "abstain"},
        {"id": "n3", "input_sha256": "c" * 64, "model_id": "m1", "seed": 17, "prediction": "error"},
        {"id": "n4", "input_sha256": "d" * 64, "model_id": "m1", "seed": 17, "prediction": "conflicting_evidence", "evidence_ids": []},
    ]
    preds.write_text("\n".join(json.dumps(r) for r in p_rows) + "\n", encoding="utf-8")
    res = evaluate_predictions_jsonl(manifest, preds, task="news")
    assert res["status"] == "evaluated"
    assert res["n"] == 4
    assert res["accuracy"] == 0.5  # n1 and n4 match gold; n2=abstain and n3=error stay in denominator
    assert res["abstain_count"] == 1
    assert res["error_count"] == 1
    assert res["decisive_news_predictions"] == 2
    assert res["decisive_news_with_nonempty_evidence_ids"] == 1
    assert res["correct_news_with_nonempty_evidence_ids"] == 1


# ---------------------------------------------------------------------------
# Registry strict own-weights vs opt-in pretrained profile support
# ---------------------------------------------------------------------------
def test_registry_own_weights_vs_pretrained_profile(tmp_path: Path):
    m_dir = tmp_path / "models"
    m_dir.mkdir()
    w_own = m_dir / "own.pt"
    w_pre = m_dir / "pre.pt"
    w_own.write_bytes(b"own-weights-bytes")
    w_pre.write_bytes(b"pretrained-weights-bytes")

    own_manifest = AssetManifest(
        asset_id="own_img",
        task="image_synthesis",
        provider="veritas_local",
        source="local",
        revision="1.0",
        license="MIT",
        weight_filename="own.pt",
        weight_origin="own_weights",
    )
    pre_manifest = AssetManifest(
        asset_id="pre_img",
        task="image_synthesis",
        provider="hf_local",
        source="local_mirror",
        revision="1.0",
        license="Apache-2.0",
        weight_filename="pre.pt",
        weight_origin="pretrained_head",
    )
    fix_manifest = AssetManifest(
        asset_id="fix_img",
        task="image_synthesis",
        provider="veritas_local",
        source="smoke",
        revision="0.1",
        license="MIT",
        weight_filename="own.pt",
        weight_origin="own_weights",
        is_fixture_model=True,
    )

    reg_own = ModelRegistry(m_dir, offline_only=True, model_profile="own_weights")
    reg_own.register(own_manifest)
    reg_own.register(pre_manifest)
    reg_own.register(fix_manifest)

    assert reg_own.verify_asset("own_img")[0] is True
    assert reg_own.is_eligible_for_own_target("own_img")[0] is True
    ok_pre, msg_pre, _ = reg_own.verify_asset("pre_img")
    assert ok_pre is False and "Strict own_weights profile refuses pretrained" in msg_pre
    assert reg_own.is_eligible_for_own_target("pre_img")[0] is False
    assert reg_own.is_eligible_for_own_target("fix_img")[0] is False

    reg_pre = ModelRegistry(m_dir, offline_only=True, model_profile="pretrained")
    reg_pre.register(pre_manifest)
    assert reg_pre.verify_asset("pre_img")[0] is True
    assert reg_pre.is_eligible_for_own_target("pre_img")[0] is False

    with pytest.raises(ValueError):
        ModelRegistry(m_dir, model_profile="invalid_profile")


# ---------------------------------------------------------------------------
# CLI subcommands: train, evaluate, compare, benchmark
# ---------------------------------------------------------------------------
def test_cli_new_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VERITAS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("VERITAS_MODEL_DIR", str(tmp_path / "models"))

    # 1. train without real trainer/manifest returns honest blocked code 2
    rc = cli_main(["train", "--task", "video", "--out-dir", str(tmp_path / "t")])
    out = json.loads(capsys.readouterr().out)
    assert rc in (0, 2)
    if rc == 2:
        assert out["status"] == "blocked"

    # 2. compare
    cmp_in = tmp_path / "cmp.jsonl"
    cmp_in.write_text(
        json.dumps(
            {
                "id": "x1",
                "claim_text": "This image is not fake",
                "is_manipulation_claim": True,
                "evidence_verdict": "insufficient_evidence",
                "gold_verdict": "refuted",
                "media_tracks": [_manip_track(0.9).model_dump()],
                "context_status": "insufficient_evidence",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(["compare", "--input", str(cmp_in)]) == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert set(cmp_out["policies"].keys()) == set(ALL_FUSION_POLICIES)

    # 3. evaluate
    m_path = tmp_path / "m.jsonl"
    p_path = tmp_path / "p.jsonl"
    m_path.write_text(
        json.dumps({"id": "i1", "task": "image", "label": "camera", "split": "test", "sha256": "1" * 64}) + "\n",
        encoding="utf-8",
    )
    p_path.write_text(
        json.dumps({"id": "i1", "input_sha256": "1" * 64, "model_id": "m", "seed": 17, "prediction": "camera"}) + "\n",
        encoding="utf-8",
    )
    assert cli_main(["evaluate", "--task", "image", "--manifest", str(m_path), "--predictions", str(p_path)]) == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["accuracy"] == 1.0

    # 4. benchmark
    assert cli_main(["benchmark", "--repeats", "2"]) == 0
    bm_out = json.loads(capsys.readouterr().out)
    assert bm_out["scope"] == "runtime_telemetry_only_not_model_accuracy"
    assert bm_out["model_profile"] == "own_weights"

    # 5. provision with explicit pretrained profile
    assert cli_main(["provision", "--model-profile", "pretrained"]) == 0
    prov_out = json.loads(capsys.readouterr().out)
    assert all(m["model_profile"] == "pretrained" for m in prov_out)
