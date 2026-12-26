"""Run controlled ablations, fusion policy comparison sweep, latency, and export reports/experiments.md."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from veritas.config import Settings
from veritas.contracts import DetectorOutput
from veritas.engine import Engine
from veritas.training.metrics import latency_percentiles, recall_at_k
from veritas.training.train import run_all_training_smoke

PRODUCT = Path(__file__).resolve().parents[1]


class _FixedDetector:
    def __init__(self, score: float):
        self.name = "controlled_sweep_stub"
        self.revision = "exp-1.0"
        self.score = score

    def predict(self, image_rgb, metadata=None):
        return DetectorOutput(
            assessment="manipulation_indicated" if self.score >= 0.5 else "no_signal_detected",
            status="completed",
            raw_score=self.score,
            provider=self.name,
            model_revision=self.revision,
        )


def main() -> None:
    out_dir = PRODUCT / ".cache" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_smoke = run_all_training_smoke(out_dir)

    # Controlled fusion policy comparison across 4 synthetic scenarios (S43/N03/N32)
    scenarios = [
        ("event_supported_real", "Pune metro line extension opened for passengers on 20 December 2026", 0.10, "supported"),
        ("event_supported_false_alarm", "Pune metro line extension opened for passengers on 20 December 2026", 0.90, "supported"),
        ("event_refuted", "Pune metro line extension opened for passengers on 20 December 2021", 0.10, "refuted"),
        ("manipulation_claim_high", "This photo is a synthetic AI-generated fake image", 0.92, "supported"),
    ]
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (80, 120, 160)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    policy_results: dict[str, list[dict[str, str]]] = {}
    latencies: list[float] = []
    with tempfile.TemporaryDirectory() as td:
        for policy in ("evidence_only", "always_included", "relevance_gated"):
            rows = []
            for name, claim, score, expected in scenarios:
                cfg = Settings.from_env(data_dir=Path(td) / f"{policy}_{name}", model_dir=Path(td) / "m", profile="offline")
                eng = Engine(settings=cfg, image_detector=_FixedDetector(score), enable_ocr=False)
                eng.ensure_test_corpus_loaded()
                t0 = time.perf_counter()
                rep = eng.analyze(media=png_bytes, media_filename="x.png", claim=claim, as_of="2026-12-25T12:00:00Z", fusion_policy=policy, use_fixtures=True)
                latencies.append((time.perf_counter() - t0) * 1000)
                rows.append({"scenario": name, "expected": expected, "got": rep.claims[0].verdict})
            policy_results[policy] = rows

    # Retrieval Recall@5 on isolated test corpus
    with tempfile.TemporaryDirectory() as td:
        cfg = Settings.from_env(data_dir=Path(td), model_dir=Path(td) / "m")
        eng = Engine(settings=cfg)
        eng.ensure_test_corpus_loaded()
        queries = [
            ("Nagpur waterlogging 2021", {"fix_nagpur_2021_p1"}),
            ("500 crore solar subsidy Maharashtra", {"fix_conflict_a_p1", "fix_conflict_b_p1"}),
            ("Pune metro extension 12 stations", {"fix_illust_event_p1"}),
            ("पुणे मेट्रोचा नवीन टप्पा 2026", {"fix_marathi_sample_p1"}),
        ]
        retrieved, relevant = [], []
        for q, rel in queries:
            acc, _ = eng.retriever.retrieve(q, as_of="2026-12-25T12:00:00+05:30", limit=5, include_fixtures=True)
            retrieved.append([e.passage_id for e in acc])
            relevant.append(rel)
        r5 = recall_at_k(retrieved, relevant, k=5)

    lat = latency_percentiles(latencies)
    summary = {
        "scope": "procedural_and_local_fixture_only",
        "training_smoke": train_smoke,
        "fusion_policy_comparison": policy_results,
        "retrieval_recall_at_5_fixture": r5,
        "latency_ms": lat,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Veritas Experiment & Plumbing Report",
        "",
        "> **Scope notice:** All measurements below come from procedural CPU fixtures and the isolated local test corpus (`veritas/fixtures/test_corpus.jsonl`). They validate training plumbing, checkpoint reload, retrieval ranking, and policy logic. **They are NOT real-world accuracy benchmarks.**",
        "",
        "## Prior literature anchor (never presented as our scores)",
        "- **S43** (Sagar et al., local PDF pp. 21–22, Tables 1–2): evidence-only vs hybrid F1 of **0.81 vs 0.74** on MMFakeBench and **0.55 vs 0.51** on DGM4. This motivates keeping `evidence_only` as our default policy.",
        "- **N03**: on MOCHEG, adding retrieved images lowered Llama-3.2-V macro-F1 from 0.495 to 0.393, motivating `relevance_gated` testing.",
        "- **S09**: open deepfake detectors showed sharp AUC declines in-the-wild (pp. 6–7, 16–17).",
        "",
        "## Original model training/reload plumbing (CPU, procedural fixtures)",
        "| Model | Weights Changed | Initial Loss | Final Loss | Reload Max Diff |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in train_smoke.items():
        losses = v.get("losses", [])
        md.append(
            f"| `{k}` | {v['weights_changed']} | {losses[0] if losses else '—'} | {losses[-1] if losses else '—'} | {v.get('reload_max_diff', '—')} |"
        )
    md += [
        "",
        "## Controlled fusion policy comparison (fixed corpus + stub detector)",
        "| Scenario | Detector Score | Expected | `evidence_only` | `always_included` | `relevance_gated` |",
        "|---|---:|---|---|---|---|",
    ]
    for idx, (name, _, score, expected) in enumerate(scenarios):
        eo = policy_results["evidence_only"][idx]["got"]
        ai = policy_results["always_included"][idx]["got"]
        rg = policy_results["relevance_gated"][idx]["got"]
        md.append(f"| `{name}` | {score:.2f} | `{expected}` | `{eo}` | `{ai}` | `{rg}` |")

    md += [
        "",
        "## Retrieval & Latency (local fixture corpus, Apple Silicon M1 CPU)",
        f"- **Recall@5 (4 multilingual fixture queries):** `{r5}`",
        f"- **End-to-end controlled analysis latency:** p50 = `{lat['p50_ms']} ms`, p95 = `{lat['p95_ms']} ms` (OCR disabled during sweep)",
        "",
        "## Real-world evaluation status",
        "- **Blocked** until permitted labeled real-world datasets (e.g., licensed deepfake video/image/audio sets + human-verified multilingual claim pairs) and optional pretrained checkpoints are provisioned locally.",
    ]
    (PRODUCT / "reports" / "experiments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote experiments report and summary (Recall@5={r5}, p50={lat['p50_ms']}ms)")


if __name__ == "__main__":
    main()
