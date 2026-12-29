"""Offline fusion-policy comparison, honest prediction evaluation, and local runtime benchmarking.

Key invariants:
- Never fabricates scores; empty or missing datasets return honest status="no_records" / "blocked".
- All 5 comparable offline policies run against the EXACT same fixed evidence snapshot and shared
  downstream rule (`evaluate_fusion_decision` -> `_apply_shared_forensic_rule`).
- Review burden (review_flag_count / review_burden_rate) is reported separately from accuracy.
- Abstentions and errors stay in the denominator for every evaluation metric.
"""
from __future__ import annotations

import json
import math
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from veritas.schemas import ClaimReport, ClaimVerdict, TrackSignal
from veritas.training.metrics import latency_percentiles
from veritas.verification.fusion import (
    ALL_FUSION_POLICIES,
    evaluate_fusion_decision,
    fit_oof_policy_router,
    normalize_policy_name,
)

TASK_LABELS: dict[str, tuple[str, ...]] = {
    "image": ("camera", "synthetic"),
    "video": ("authentic", "manipulated"),
    "audio": ("bona_fide", "spoof"),
    "news": ("supported", "refuted", "insufficient_evidence", "conflicting_evidence"),
}


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, float | None]:
    """Descriptive 95% Wilson score interval."""
    if total <= 0:
        return {"low": None, "high": None}
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {"low": round(max(0.0, center - half), 4), "high": round(min(1.0, center + half), 4)}


def paired_cluster_bootstrap_ci(
    hits_a: list[int],
    hits_b: list[int],
    groups: list[str],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float | None]:
    """Paired cluster bootstrap 95% CI for mean(a - b), resampling disjoint groups."""
    if len(hits_a) != len(hits_b) or len(hits_a) != len(groups) or not hits_a:
        return {"mean_diff": None, "ci_low": None, "ci_high": None, "n_groups": 0}
    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[str(g)].append(idx)
    group_keys = sorted(by_group.keys())
    if len(group_keys) < 2:
        mean_diff = float(np.mean(np.asarray(hits_a) - np.asarray(hits_b)))
        return {"mean_diff": round(mean_diff, 4), "ci_low": None, "ci_high": None, "n_groups": len(group_keys)}

    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    group_sums = np.asarray([float(np.sum(a[by_group[k]] - b[by_group[k]])) for k in group_keys], dtype=np.float64)
    group_sizes = np.asarray([float(len(by_group[k])) for k in group_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    ng = len(group_keys)
    for i in range(n_boot):
        pick = rng.integers(0, ng, size=ng)
        diffs[i] = float(np.sum(group_sums[pick]) / np.sum(group_sizes[pick]))
    return {
        "mean_diff": round(float(np.sum(group_sums) / np.sum(group_sizes)), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "n_groups": ng,
    }


def _coerce_claim(raw: dict[str, Any], idx: int) -> ClaimReport:
    if isinstance(raw.get("claim"), ClaimReport):
        return raw["claim"]
    text = str(raw.get("claim_text") or raw.get("text") or "")
    ev = str(raw.get("evidence_verdict") or "insufficient_evidence")
    return ClaimReport(
        id=str(raw.get("id") or f"rec_{idx}"),
        text=text,
        is_manipulation_claim=bool(raw.get("is_manipulation_claim", False)),
        verdict=ev,  # type: ignore[arg-type]
        evidence_only_verdict=ev,  # type: ignore[arg-type]
        evidence_ids=list(raw.get("evidence_ids") or []),
    )


def _coerce_tracks(raw_tracks: list[Any] | None) -> list[TrackSignal]:
    out: list[TrackSignal] = []
    for t in raw_tracks or []:
        if isinstance(t, TrackSignal):
            out.append(t)
        elif isinstance(t, dict):
            out.append(TrackSignal.model_validate(t))
    return out


def _compute_classification_metrics(
    gold: list[str],
    preds: list[str],
    labels: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    n = len(gold)
    if n == 0:
        return {"n": 0, "accuracy": None, "macro_f1": None, "balanced_accuracy": None}
    label_set = list(labels) if labels else sorted(set(gold))
    correct = sum(1 for g, p in zip(gold, preds) if g == p)
    acc = correct / n

    counts = Counter(gold)
    majority_label, majority_count = counts.most_common(1)[0]
    majority_acc = majority_count / n

    per_class_recall: dict[str, float | None] = {}
    recalls_present: list[float] = []
    confusion: dict[str, dict[str, int]] = {}
    for gl in label_set:
        row_gold = [i for i, g in enumerate(gold) if g == gl]
        c_row: Counter[str] = Counter(preds[i] for i in row_gold)
        confusion[gl] = dict(sorted(c_row.items()))
        if row_gold:
            r = c_row.get(gl, 0) / len(row_gold)
            per_class_recall[gl] = round(r, 4)
            recalls_present.append(r)
        else:
            per_class_recall[gl] = None

    macro_f1 = float(f1_score(gold, preds, labels=label_set, average="macro", zero_division=0))
    bal_acc = float(np.mean(recalls_present)) if recalls_present else 0.0
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "wilson_95": wilson_interval(correct, n),
        "majority_class": majority_label,
        "majority_baseline_accuracy": round(majority_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "per_class_recall": per_class_recall,
        "abstain_count": sum(1 for p in preds if p == "abstain"),
        "error_count": sum(1 for p in preds if p == "error"),
        "confusion_matrix": confusion,
    }


def load_policy_benchmark_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load fixed-evidence policy comparison records from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "gold_verdict" not in obj or "evidence_verdict" not in obj:
                raise ValueError(f"Line {lineno} missing required keys 'gold_verdict' and/or 'evidence_verdict'.")
            rows.append(obj)
    return rows


def compare_fusion_policies(
    records: list[dict[str, Any]],
    *,
    policies: tuple[str, ...] | list[str] = ALL_FUSION_POLICIES,
    include_oof_router: bool = False,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare offline fusion policies on identical fixed evidence with a shared downstream rule."""
    if not records:
        return {
            "status": "no_records",
            "n": 0,
            "policies": {},
            "note": "No fixed-evidence records supplied; no scores fabricated.",
        }

    prepared: list[dict[str, Any]] = []
    for idx, raw in enumerate(records):
        claim = _coerce_claim(raw, idx)
        tracks = _coerce_tracks(raw.get("media_tracks"))
        ev_verdict: ClaimVerdict = str(raw["evidence_verdict"])  # type: ignore[assignment]
        gold_verdict = str(raw["gold_verdict"])
        ctx_status = str(raw.get("context_status") or "not_applicable")
        group_id = str(raw.get("group_id") or raw.get("event_group") or f"row_{idx}")
        prepared.append(
            {
                "id": claim.id,
                "claim": claim,
                "media_tracks": tracks,
                "evidence_verdict": ev_verdict,
                "gold_verdict": gold_verdict,
                "context_status": ctx_status,
                "group_id": group_id,
            }
        )

    gold = [r["gold_verdict"] for r in prepared]
    groups = [r["group_id"] for r in prepared]
    labels = sorted(set(gold) | {"supported", "refuted", "insufficient_evidence", "conflicting_evidence"})
    canonical_policies = [normalize_policy_name(p) for p in policies]
    # Keep deterministic unique order while always computing evidence_only baseline for diffs.
    run_policies = list(dict.fromkeys(["evidence_only", *canonical_policies]))

    policy_outputs: dict[str, dict[str, Any]] = {}
    eo_preds: list[str] = []
    eo_hits: list[int] = []

    for pol in run_policies:
        preds: list[str] = []
        gate_opens = 0
        review_flags = 0
        for r in prepared:
            dec = evaluate_fusion_decision(
                pol,
                r["claim"],
                r["evidence_verdict"],
                r["media_tracks"],
                r["context_status"],
            )
            preds.append(dec.verdict)
            if dec.gate_opened:
                gate_opens += 1
            if dec.review_flagged:
                review_flags += 1

        hits = [1 if p == g else 0 for p, g in zip(preds, gold)]
        if pol == "evidence_only":
            eo_preds = preds
            eo_hits = hits

        metrics = _compute_classification_metrics(gold, preds, labels=labels)
        overrides = sum(1 for p, e in zip(preds, eo_preds) if p != e)
        helpful = sum(1 for p, e, g in zip(preds, eo_preds, gold) if p != e and p == g and e != g)
        harmful = sum(1 for p, e, g in zip(preds, eo_preds, gold) if p != e and p != g and e == g)
        metrics.update(
            {
                "policy": pol,
                "gate_open_count": gate_opens,
                "gate_open_rate": round(gate_opens / len(prepared), 4),
                "review_flag_count": review_flags,
                "review_burden_rate": round(review_flags / len(prepared), 4),
                "override_count": overrides,
                "helpful_overrides": helpful,
                "harmful_overrides": harmful,
                "paired_vs_evidence_only": (
                    {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_groups": len(set(groups))}
                    if pol == "evidence_only"
                    else paired_cluster_bootstrap_ci(hits, eo_hits, groups, n_boot=n_boot, seed=seed)
                ),
            }
        )
        policy_outputs[pol] = metrics

    out: dict[str, Any] = {
        "status": "completed",
        "shared_downstream_rule": "_apply_shared_forensic_rule",
        "default_policy": "evidence_only",
        "n": len(prepared),
        "n_groups": len(set(groups)),
        "policies": {p: policy_outputs[p] for p in dict.fromkeys(canonical_policies)},
    }
    if include_oof_router:
        out["oof_learned_router"] = fit_oof_policy_router(prepared, seed=seed)
    return out


def evaluate_predictions_jsonl(
    manifest_path: Path,
    predictions_path: Path,
    *,
    task: str,
    target_accuracy: float = 0.90,
) -> dict[str, Any]:
    """Evaluate a benchmark predictions JSONL against the matching test split manifest honestly.

    Note: Keeps `abstain`/`error` in the denominator and tracks news citation coverage separately;
    `Veritas-Agent/score.py` remains the authoritative final locked-evaluation scorer.
    """
    if task not in TASK_LABELS:
        raise ValueError(f"Unsupported task={task!r}; expected one of {tuple(TASK_LABELS.keys())}")
    if not manifest_path.is_file() or not predictions_path.is_file():
        return {
            "status": "blocked",
            "task": task,
            "reason": f"Missing manifest ({manifest_path}) or predictions ({predictions_path}).",
        }

    test_rows: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("task", task) == task and obj.get("split") == "test":
                test_rows[str(obj["id"])] = obj

    if not test_rows:
        return {
            "status": "blocked",
            "task": task,
            "reason": f"No split='test' rows found for task={task!r} in {manifest_path}.",
        }

    pred_rows: dict[str, dict[str, Any]] = {}
    with predictions_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = str(obj["id"])
            if rid in pred_rows:
                raise ValueError(f"Duplicate prediction id={rid!r} at line {lineno}")
            pred_rows[rid] = obj

    missing = sorted(set(test_rows.keys()) - set(pred_rows.keys()))
    extra = sorted(set(pred_rows.keys()) - set(test_rows.keys()))
    if missing or extra:
        raise ValueError(f"Prediction ID mismatch: missing={len(missing)}, extra={len(extra)}")

    gold: list[str] = []
    preds: list[str] = []
    decisive_news_total = 0
    decisive_news_with_ev = 0
    correct_news_with_ev = 0
    for rid in sorted(test_rows.keys()):
        g_row = test_rows[rid]
        p_row = pred_rows[rid]
        expected_sha = g_row.get("sha256")
        if expected_sha and p_row.get("input_sha256") != expected_sha:
            raise ValueError(f"input_sha256 mismatch for id={rid!r}")
        g = str(g_row["label"])
        p = str(p_row["prediction"])
        gold.append(g)
        preds.append(p)
        if task == "news" and p in ("supported", "refuted", "conflicting_evidence"):
            decisive_news_total += 1
            ev_ids = p_row.get("evidence_ids")
            has_ev = isinstance(ev_ids, list) and any(str(x).strip() for x in ev_ids)
            if has_ev:
                decisive_news_with_ev += 1
                if p == g:
                    correct_news_with_ev += 1

    metrics = _compute_classification_metrics(gold, preds, labels=TASK_LABELS[task])
    acc = metrics["accuracy"]
    result: dict[str, Any] = {
        "status": "evaluated",
        "task": task,
        "manifest_path": str(manifest_path),
        "predictions_path": str(predictions_path),
        "target_accuracy": target_accuracy,
        "meets_target": bool(acc is not None and acc >= target_accuracy),
        "gap_pct_points": round((acc - target_accuracy) * 100.0, 2) if acc is not None else None,
        **metrics,
    }
    if task == "news":
        result["decisive_news_predictions"] = decisive_news_total
        result["decisive_news_with_nonempty_evidence_ids"] = decisive_news_with_ev
        result["correct_news_with_nonempty_evidence_ids"] = correct_news_with_ev
        result["evidence_citation_rate"] = (
            round(decisive_news_with_ev / decisive_news_total, 4) if decisive_news_total else None
        )
    return result


def run_local_benchmark_suite(engine: Any, *, repeats: int = 5) -> dict[str, Any]:
    """Measure local runtime latency, RSS memory, and model directory disk footprint.

    Strictly system/runtime telemetry — never reports model accuracy.
    """
    n_rep = max(1, int(repeats))
    t_cold = time.perf_counter()
    engine.analyze(claim="System latency probe without evidence.", as_of="2026-12-25T12:00:00Z")
    cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

    warm_samples: list[float] = []
    for i in range(n_rep):
        t0 = time.perf_counter()
        engine.analyze(
            claim=f"Pune metro extension opened on 20 December 2026 (probe {i}).",
            as_of="2026-12-25T12:00:00Z",
        )
        warm_samples.append((time.perf_counter() - t0) * 1000.0)

    model_dir = Path(engine.settings.model_dir)
    weight_bytes = 0
    weight_files = 0
    if model_dir.is_dir():
        for p in model_dir.rglob("*"):
            if p.is_file():
                weight_bytes += p.stat().st_size
                weight_files += 1

    # macOS ru_maxrss is in bytes; Linux is in KiB.
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = raw_rss / (1024 * 1024) if sys.platform == "darwin" else raw_rss / 1024.0

    manifests = engine.registry.list_manifests()
    return {
        "scope": "runtime_telemetry_only_not_model_accuracy",
        "model_profile": getattr(engine.registry, "model_profile", "own_weights"),
        "offline_only": bool(engine.settings.is_offline),
        "cold_text_latency_ms": cold_ms,
        "warm_text_latency": latency_percentiles(warm_samples),
        "repeats": n_rep,
        "peak_rss_mb": round(float(peak_rss_mb), 2),
        "model_dir": str(model_dir),
        "model_weight_files": weight_files,
        "model_weight_total_mb": round(weight_bytes / (1024 * 1024), 4),
        "available_models": sum(1 for m in manifests if m.get("available")),
        "total_registered_models": len(manifests),
        "own_target_eligible_models": sum(1 for m in manifests if m.get("eligible_for_own_target")),
    }


def format_policy_comparison_markdown(result: dict[str, Any]) -> str:
    """Format `compare_fusion_policies` output as a concise Markdown table."""
    if result.get("status") != "completed":
        return f"Policy comparison status: {result.get('status')} — {result.get('note', '')}"
    lines = [
        "| Policy | N | Accuracy | Macro F1 | Gate Open Rate | Review Burden | Overrides | Helpful | Harmful | Delta vs EO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pol, m in result["policies"].items():
        delta = m["paired_vs_evidence_only"]["mean_diff"]
        lines.append(
            f"| `{pol}` | {m['n']} | {m['accuracy']} | {m['macro_f1']} | {m['gate_open_rate']} | "
            f"{m['review_burden_rate']} | {m['override_count']} | {m['helpful_overrides']} | "
            f"{m['harmful_overrides']} | {delta} |"
        )
    return "\n".join(lines)
