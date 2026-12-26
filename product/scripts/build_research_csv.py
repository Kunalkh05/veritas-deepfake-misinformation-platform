"""Generate product/reports/research.csv from harness research/sources.json and local index."""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[2]
PRODUCT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((HARNESS / "research" / "sources.json").read_text(encoding="utf-8"))
DB_PATH = HARNESS / ".local" / "pages.sqlite"

# Specific engineering decisions anchored to modules and tests in product/
OVERRIDES: dict[str, tuple[str, str, str]] = {
    "S01": ("compare", "Keep all frames of a source video in one split; define compression protocol distinct from FaceForensics++.", "veritas/training/manifest.py; tests/test_contract_cases.py::test_leakage"),
    "S02": ("compare", "Use as cross-source external video test note; avoid relying on celebrity-only clips for everyday reliability.", "docs/data.md; veritas/training/evaluate.py"),
    "S03": ("adopt", "Enforce actor/identity-disjoint splits and record face-detection failure rate explicitly.", "veritas/training/manifest.py; veritas/media/video.py"),
    "S04": ("adopt", "Compare clip predictions before and after compression/distortion to isolate degradation effects.", "veritas/training/evaluate.py; docs/data.md"),
    "S05": ("adopt", "Aggregate uncertainty at independent video level so long clips do not dominate confidence intervals.", "veritas/training/metrics.py; veritas/media/video.py"),
    "S06": ("caution", "Only present localized regions or timestamps as evidence when backed by time/spatial labels.", "veritas/media/image.py; veritas/media/video.py"),
    "S07": ("adopt", "Hold out entire manipulation families and report edited faces separately from full synthesis.", "veritas/training/manifest.py; veritas/schemas.py"),
    "S08": ("adopt", "Lock unified face crop, deterministic frame budget, and scoring rule before comparing architectures.", "veritas/media/video.py; veritas/training/evaluate.py"),
    "S09": ("adopt", "Expect sharp in-the-wild AUC drops vs older benchmarks; calibrate separately and report abstention.", "docs/model-cards.md; veritas/verification/fusion.py"),
    "S10": ("compare", "Evaluate face swaps, reenactment, and talking-face categories individually.", "docs/data.md; veritas/schemas.py"),
    "S11": ("compare", "Distinguish full synthesis from local face edits across images and videos.", "veritas/models/image_forensics.py; veritas/models/video_forensics.py"),
    "S12": ("caution", "Record generation provenance/date when testing commercial generators; treat as non-stationary.", "docs/data.md; veritas/training/manifest.py"),
    "S13": ("compare", "Boundary-based edits differ from fully generated images; keep edit-type taxonomy separate.", "veritas/models/image_forensics.py"),
    "S14": ("adopt", "Split identities before any synthetic blending augmentation to block near-duplicate leakage.", "veritas/training/manifest.py; tests/test_contract_cases.py::test_leakage"),
    "S15": ("compare", "Compare single-source, pooled, and domain-aware evaluation slices instead of naive pooling.", "veritas/training/evaluate.py; docs/data.md"),
    "S16": ("caution", "Test frequency/wavelet cues under resizing and JPEG compression to guard against brittle shortcuts.", "veritas/models/image_forensics.py; scripts/run_experiments.py"),
    "S17": ("caution", "Hold out languages and generators separately for multilingual AV benchmarks (confirm IEEE Big Data 2026 proceedings).", "docs/data.md; veritas/schemas.py"),
    "S18": ("adopt", "Test audio-only, visual-only, and joint AV manipulations as separate tracks and slices.", "veritas/engine.py; tests/test_contract_cases.py::test_speech"),
    "S19": ("adopt", "Enforce generator-disjoint evaluation and matched JPEG/resolution settings to expose format shortcuts.", "veritas/training/manifest.py; veritas/models/image_forensics.py"),
    "S20": ("adopt", "Implement frozen embedding + linear probe baseline alongside original RGB+FFT+high-pass CNN before fine-tuning.", "veritas/models/image_forensics.py; tests/test_models_training.py"),
    "S21": ("adopt", "Support chronological/newer-period held-out splits to estimate detector aging and inpainting gaps.", "veritas/training/manifest.py; docs/data.md"),
    "S22": ("adopt", "Include log FFT magnitude branch and compare RGB vs frequency features under matched JPEG settings.", "veritas/models/image_forensics.py; scripts/run_experiments.py"),
    "S23": ("compare", "Track diffusion-synthesized faces separately from general synthetic images and swaps.", "veritas/schemas.py; docs/model-cards.md"),
    "S24": ("compare", "Record memory/latency budget when comparing adapter-based VLM detectors vs lightweight frozen probes.", "veritas/registry.py; docs/model-cards.md"),
    "S25": ("caution", "Record resizing/crop transforms separately from original bytes so preprocessing effects stay auditable.", "veritas/media/image.py"),
    "S26": ("compare", "Keep high-resolution native-size evaluation slices distinct from compressed social-media copies.", "veritas/media/image.py; docs/data.md"),
    "S27": ("adopt", "Dual/multi-branch fusion (RGB + FFT + high-pass residual) with branch ablation support.", "veritas/models/image_forensics.py; scripts/run_experiments.py"),
    "S28": ("caution", "Use as taxonomy of failure modes; trace specific metrics back to primary experimental papers.", "docs/architecture.md; docs/model-cards.md"),
    "S29": ("caution", "Audit distant-supervision labels and satire categories before treating labels as verified facts.", "docs/data.md"),
    "S30": ("adopt", "Support unchanged image paired with matched vs mismatched caption; media signals stay invariant.", "veritas/verification/context.py; tests/test_contract_cases.py::test_same_image"),
    "S31": ("adopt", "Compare submitted caption against retrieved provenance captions for the same image hash/pHash.", "veritas/retrieval/matcher.py; veritas/verification/context.py"),
    "S32": ("adopt", "Explain wrong person/place/date/event fields with bound evidence passage IDs.", "veritas/verification/context.py; veritas/verification/explain.py"),
    "S33": ("adopt", "Separate media forensics, claim extraction, context alignment, evidence retrieval, and verdict explanation stages.", "veritas/engine.py; docs/architecture.md"),
    "S34": ("caution", "Do not conflate backbone change with modality gain; hold encoders fixed across fusion ablations.", "scripts/run_experiments.py; reports/experiments.md"),
    "S35": ("caution", "Require explicit localization labels before presenting phrase or pixel highlights as verified edits.", "veritas/schemas.py; docs/model-cards.md"),
    "S36": ("exclude", "Two-page AAAI student abstract with limited experimental detail; not used as a design baseline.", "reports/research.csv"),
    "S37": ("adopt", "Check event-level consistency (who/what/when/where/event) beyond entity overlap.", "veritas/verification/context.py; tests/test_contract_cases.py::test_misleading_pair"),
    "S38": ("compare", "Hold out both publisher and generator to avoid formatting/style shortcuts in multimodal news.", "veritas/training/manifest.py; docs/data.md"),
    "S39": ("adopt", "Route low visual-text similarity or generic thumbnails to insufficient_evidence/review instead of auto-refuting.", "veritas/verification/context.py"),
    "S40": ("adopt", "Deduplicate syndicated copies so repeated reprints count as one independent source.", "veritas/retrieval/bm25.py; tests/test_contract_cases.py::test_conflict"),
    "S41": ("compare", "Keep ranked evidence retrieval baseline transparent and auditable before graph reasoning.", "veritas/retrieval/bm25.py; veritas/verification/explain.py"),
    "S42": ("compare", "Provide explicit local-only offline baseline when labeled data or heavy MLLMs are unavailable.", "veritas/config.py; veritas/engine.py"),
    "S43": ("adopt", "Prior Tables 1-2 (pp.21-22) show hybrid F1 0.74 vs evidence-only 0.81 (MMFakeBench) and 0.51 vs 0.55 (DGM4); default to evidence_only and test 3 policies.", "veritas/verification/fusion.py; tests/test_contract_cases.py::test_event_invariance"),
    "S44": ("adopt", "Track possible_omission field in context assessment when preview lacks key qualification.", "veritas/verification/context.py; veritas/schemas.py"),
    "S45": ("caution", "Require independent retrieved evidence passages for every pro/con argument; never invent citations.", "veritas/verification/explain.py"),
    "S46": ("exclude", "Comment-tree social propagation features are absent at upload time; excluded from core upload verifier.", "veritas/engine.py"),
    "S47": ("adopt", "Measure retrieval quality separately from verdict quality across multilingual inputs.", "veritas/training/metrics.py; docs/data.md"),
    "S48": ("compare", "Report English, Hindi, Marathi, and Hinglish coverage and results separately.", "veritas/text/language.py; tests/test_contract_cases.py::test_language"),
    "S49": ("caution", "Exclude speaker history metadata shortcuts from truth scoring; verify assertions against evidence.", "veritas/verification/entailment.py"),
    "S50": ("adopt", "Use supported/refuted/insufficient_evidence (+ conflicting_evidence/not_checkable) and keep missing evidence distinct from refutation.", "veritas/schemas.py; tests/test_contract_cases.py::test_evidence_gap"),
    "S51": ("caution", "Document explicit label mapping and hold out publishers when evaluating fact-check corpora.", "docs/data.md; veritas/training/manifest.py"),
    "S52": ("adopt", "Bind every consequential verdict to checked passage IDs with citation precision checks.", "veritas/verification/explain.py; tests/test_contract_cases.py"),
    "S53": ("compare", "Keep closed-corpus vs open-retrieval metrics separated in experiment reports.", "veritas/training/evaluate.py"),
    "S54": ("adopt", "Construct contrastive matched pairs differing by a single date, location, quantity, or negation.", "tests/test_contract_cases.py; veritas/verification/structured.py"),
    "S55": ("compare", "Report per-language sample counts alongside multilingual verification metrics.", "veritas/text/language.py; veritas/training/metrics.py"),
    "S56": ("adopt", "Preserve numeric units, row/column scope, and entity bindings in structured fact comparisons.", "veritas/verification/structured.py"),
    "S57": ("adopt", "Score verdict jointly with evidence quality so unsupported lucky guesses are penalized.", "veritas/training/metrics.py; veritas/verification/explain.py"),
    "S58": ("adopt", "Measure retrieval and inference latency separately on local M1 hardware (8 GB RAM budget).", "veritas/engine.py; reports/experiments.md"),
    "S59": ("compare", "Keep structured key-value fields aligned with prose passages in ingested evidence schema.", "veritas/retrieval/store.py"),
    "S60": ("compare", "Track first-stage retrieval Recall@k separately from final claim verdict accuracy.", "veritas/training/metrics.py"),
    "S61": ("caution", "Illustrates gap between label accuracy and evidence-grounded score; never report ungrounded accuracy alone.", "reports/experiments.md"),
    "S62": ("exclude", "Never leak fact-checker justification/verdict labels into retrieval inputs.", "veritas/retrieval/bm25.py; tests/test_contract_cases.py::test_leakage"),
    "S63": ("adopt", "Verify event, date, and scope match before reusing any retrieved prior fact-check.", "veritas/verification/context.py"),
    "S64": ("compare", "Evaluate cross-lingual/multilingual claim-matching rank independently of verdict transfer.", "veritas/retrieval/bm25.py; docs/data.md"),
    "S65": ("adopt", "Distinguish checkable factual claims from opinions before running verification.", "veritas/text/claims.py"),
    "X01": ("compare", "Track FaceForensics++ separately from S01; enforce original-video-level splits.", "veritas/training/manifest.py; docs/data.md"),
    "X02": ("adopt", "Evaluate mouth-motion/AV alignment only on valid speech segments and control for dubbing/occlusion.", "veritas/media/audio.py; tests/test_contract_cases.py::test_speech"),
    "X03": ("adopt", "Hold out entire generator families during synthetic-image evaluation.", "veritas/training/manifest.py; veritas/models/image_forensics.py"),
    "X04": ("exclude", "Diffusion reconstruction error (DIRE) exceeds local M1 8 GB runtime budget; documented as optional future comparator.", "docs/architecture.md"),
    "X05": ("caution", "Do not present whole-image scores or attention maps as verified manipulation masks without box/token labels.", "veritas/media/image.py; veritas/schemas.py"),
    "X06": ("adopt", "Reconstruct dated image provenance from local/opt-in dated external sources before judging recording date.", "veritas/retrieval/matcher.py; veritas/verification/context.py"),
    "X07": ("adopt", "Enforce strict as_of time-cutoff filtering on evidence and preserve passage provenance.", "veritas/retrieval/bm25.py; tests/test_contract_cases.py::test_time_cutoff"),
    "X08": ("adopt", "Report retrieval, reasoning, and explanation metrics as separate axes.", "veritas/training/metrics.py; reports/experiments.md"),
    "X09": ("exclude", "AI-text authorship benchmark only; kept strictly outside factual truth scoring.", "docs/architecture.md"),
    "X10": ("exclude", "Curvature-based AI-text authorship detector requires heavy logits; excluded from factual verification.", "docs/architecture.md"),
    "X11": ("exclude", "Black-box AI-text authorship detection only; kept strictly outside factual truth scoring.", "docs/architecture.md"),
    "N01": ("adopt", "Preserve raw retrieved evidence passages rather than summarizing away details; report per language.", "veritas/retrieval/store.py; veritas/verification/explain.py"),
    "N02": ("caution", "Check-worthiness scoring is distinct from veracity; never use it as a truth score.", "veritas/text/claims.py"),
    "N03": ("adopt", "Motivates relevance-gated fusion policy; keep image-as-evidence distinct from forgery-detector scores.", "veritas/verification/fusion.py; scripts/run_experiments.py"),
    "N04": ("adopt", "Break errors down by text assertion, visual manipulation, and image-text mismatch axes.", "veritas/schemas.py; docs/model-cards.md"),
    "N05": ("caution", "Report claim-level and video-level metrics separately; hard benchmarks do not reflect everyday prevalence.", "veritas/training/metrics.py; docs/model-cards.md"),
    "N06": ("adopt", "Sample deterministic spread across duration plus bounded shot/scene changes.", "veritas/media/video.py"),
    "N07": ("caution", "Keep shared-task evidence-weighted metric distinct from plain accuracy.", "veritas/training/metrics.py"),
    "N08": ("adopt", "Cache verified media provenance separately and re-evaluate each new caption against it.", "veritas/retrieval/store.py; tests/test_contract_cases.py::test_same_image"),
    "N09": ("adopt", "Leave unknown meta-context fields empty/insufficient_evidence rather than fabricating stories.", "veritas/verification/context.py"),
    "N10": ("adopt", "Reject topic/embedding similarity alone when date, person, or location conflicts.", "veritas/verification/context.py; tests/test_contract_cases.py::test_misleading_pair"),
    "N11": ("adopt", "Track stance (support/contradict/neutral) per evidence passage and retain credible opposing sources.", "veritas/retrieval/bm25.py; veritas/verification/entailment.py"),
    "N12": ("compare", "Separate natural repost mismatches from synthetic caption swaps in evaluation notes.", "docs/data.md"),
    "N13": ("adopt", "Extract claims from OCR/transcript/caption with origin span/time provenance before verifying.", "veritas/text/claims.py; veritas/media/extraction.py"),
    "N14": ("adopt", "Support low-cost lexical text retrieval route independently of media forensics and log latencies.", "veritas/retrieval/bm25.py; veritas/engine.py"),
    "N15": ("adopt", "Run supporting and contradictory retrieval passes and track Recall@k separately.", "veritas/retrieval/bm25.py; veritas/training/metrics.py"),
    "N16": ("compare", "Freeze dated test corpus snapshot with SHA-256 digest for repeatable evaluation.", "veritas/fixtures/test_corpus.jsonl; veritas/training/manifest.py"),
    "N17": ("adopt", "Separate headline/caption fit from whether the underlying event occurred.", "veritas/verification/context.py; tests/test_contract_cases.py::test_reused_clip"),
    "N18": ("compare", "Highlight specific conflicting word/field (date/location/person/quantity) in context explanations.", "veritas/verification/context.py"),
    "N19": ("caution", "Motivates reused-real-media test case; do not generalize 2019 political WhatsApp sample to all India.", "tests/test_contract_cases.py::test_reused_clip; docs/data.md"),
    "N20": ("adopt", "Tag evidence origin (human_curated vs generated vs local_fixture) and cover EN/HI/Hinglish.", "veritas/schemas.py; veritas/retrieval/store.py"),
    "N21": ("caution", "Do not use emotional/affective tone alone to establish truthfulness.", "veritas/verification/entailment.py"),
    "N22": ("caution", "Avoid treating unfamiliar breaking news as false merely due to novelty.", "veritas/verification/entailment.py"),
    "N23": ("adopt", "Verify time, place, and participants match before transferring any prior fact-check verdict.", "veritas/verification/context.py"),
    "N24": ("caution", "Report unique-claim and per-language metrics to detect repeated-match inflation.", "veritas/training/metrics.py"),
    "N25": ("compare", "Compare frame-averaged pooling baseline with temporal sequence head on video clips.", "veritas/models/video_forensics.py"),
    "N26": ("adopt", "Record missing-face and low-quality video tracks as explicit inconclusive outcomes.", "veritas/media/video.py; tests/test_contract_cases.py::test_speech"),
    "N27": ("adopt", "Include authentic dubbed speech and delayed-audio controls for AV alignment checks.", "veritas/media/audio.py; tests/test_contract_cases.py::test_speech"),
    "N28": ("adopt", "Enforce strict identity-group isolation across train/val/calibration/test splits.", "veritas/training/manifest.py; tests/test_contract_cases.py::test_leakage"),
    "N29": ("adopt", "Check image resolution/encoding metadata biases and keep balanced format controls.", "veritas/media/image.py; veritas/training/evaluate.py"),
    "N30": ("caution", "Never label heuristic saliency maps as grounded forensic explanations without region masks.", "veritas/media/image.py"),
    "N31": ("adopt", "Expose unavailable modules, limitations, and provenance transparently in web UI.", "web/src/App.tsx"),
    "N32": ("adopt", "Compare fusion policies and decision rules using fixed encoders, splits, and preprocessing.", "veritas/verification/fusion.py; scripts/run_experiments.py"),
    "N33": ("caution", "Provisional status in supplied notes; adaptive/conditional forensic gating tested as hypothesis alongside evidence_only.", "veritas/verification/fusion.py"),
    "N34": ("caution", "Provisional status in supplied notes; classification benchmark only, not dated evidence retrieval; Marathi access noted.", "docs/data.md"),
    "P01": ("caution", "IEEE abstract-only lead (RamDG++); do not conflate with RamDG; noted as future grounded retrieval work.", "docs/architecture.md"),
    "P02": ("caution", "IEEE abstract-only lead (AVoiD-DF); reinforces authentic dubbing control in AV alignment tests.", "veritas/media/audio.py"),
}

# Verified specific page hits in local SQLite index for S-papers we directly checked
CHECKED_LOCATORS = {
    "S08": ("page checked", "S08 p.2 (unified evaluation protocol)"),
    "S09": ("page checked", "S09 p.6-7, p.16-17 (in-the-wild AUC drop table)"),
    "S19": ("page checked", "S19 p.2-3, p.5, p.7-9 (cross-generator protocol)"),
    "S20": ("page checked", "S20 p.1-2, p.4, p.6, p.8 (CLIP linear probing)"),
    "S43": ("page checked", "S43 pp.21-22 Tables 1-2 (MMFakeBench/DGM4 F1)"),
    "S57": ("page checked", "S57 p.4-5, p.8, p.10-11 (joint evidence scoring)"),
}


def main() -> None:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) if DB_PATH.exists() else None
    rows = []
    for rec in SOURCES:
        rid = rec["id"]
        if rid in CHECKED_LOCATORS:
            access, locator = CHECKED_LOCATORS[rid]
        elif rid.startswith("P"):
            access = "abstract only"
            locator = f"research/notes.md ({rid}); research/sources.json"
        elif rec.get("file") and con is not None:
            hit = con.execute(
                "SELECT page FROM pages WHERE id=? AND page=1 LIMIT 1", (rid,)
            ).fetchone()
            access = "notes only" if hit else "unavailable"
            locator = f"research/notes.md ({rid}); indexed {rec.get('pages', '?')} pp. PDF"
        else:
            access = "notes only"
            locator = f"research/notes.md ({rid}); {rec.get('venue') or rec.get('status') or 'catalogue'}"
        decision, application, artifact = OVERRIDES[rid]
        rows.append(
            {
                "id": rid,
                "access": access,
                "locator": locator,
                "decision": decision,
                "application": application,
                "artifact": artifact,
            }
        )
    if con is not None:
        con.close()

    out = PRODUCT / "reports" / "research.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "access", "locator", "decision", "application", "artifact"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
