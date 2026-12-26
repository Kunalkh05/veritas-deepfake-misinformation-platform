"""Evaluation metrics: ROC-AUC, PR-AUC, F1, Recall@k, Brier/ECE, selective risk, latency p50/p95, bootstrap CI."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def safe_binary_auc(y_true: list[int], y_score: list[float]) -> dict[str, float | None]:
    if len(set(y_true)) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
    }


def classification_summary(y_true: list[int], y_pred: list[int], y_score: list[float] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(y_true),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class_f1": [round(float(x), 4) for x in f1_score(y_true, y_pred, average=None, zero_division=0)],
        "false_positives": int(sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)),
        "false_negatives": int(sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)),
    }
    if y_score is not None:
        out.update(safe_binary_auc(y_true, y_score))
        out["brier"] = round(float(np.mean((np.asarray(y_score) - np.asarray(y_true)) ** 2)), 4)
        out["ece"] = round(expected_calibration_error(y_true, y_score), 4)
    return out


def expected_calibration_error(y_true: list[int], probs: list[float], n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    pr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if yt.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (pr >= bins[i]) & (pr < bins[i + 1] if i < n_bins - 1 else pr <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / yt.size) * abs(float(np.mean(yt[mask]) - np.mean(pr[mask])))
    return float(ece)


def recall_at_k(retrieved_ids: list[list[str]], relevant_ids: list[set[str]], k: int = 5) -> float:
    if not retrieved_ids:
        return 0.0
    hits = 0
    for ret, rel in zip(retrieved_ids, relevant_ids):
        if not rel:
            continue
        if set(ret[:k]) & rel:
            hits += 1
    denom = sum(1 for rel in relevant_ids if rel)
    return round(hits / max(1, denom), 4)


def selective_risk(y_true: list[int], y_pred: list[int], confidence: list[float], threshold: float = 0.5) -> dict[str, float]:
    kept = [(t, p) for t, p, c in zip(y_true, y_pred, confidence) if c >= threshold]
    coverage = len(kept) / max(1, len(y_true))
    if not kept:
        return {"coverage": 0.0, "risk": 0.0}
    errs = sum(1 for t, p in kept if t != p)
    return {"coverage": round(coverage, 4), "risk": round(errs / len(kept), 4)}


def latency_percentiles(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float | None]:
    """Paired bootstrap 95% confidence interval for mean(a - b) grouped at sample/event level."""
    n = len(scores_a)
    if n < 5 or n != len(scores_b):
        return {"mean_diff": None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(a[idx] - b[idx]))
    return {
        "mean_diff": round(float(np.mean(a - b)), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
    }


def temperature_scale(logits: np.ndarray, labels: np.ndarray) -> float:
    """Simple 1D grid search temperature scaling on a disjoint calibration split."""
    best_t = 1.0
    best_nll = math.inf
    for t in np.linspace(0.3, 4.0, 75):
        scaled = logits / t
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        ex = np.exp(scaled)
        probs = ex / ex.sum(axis=1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1.0)
        nll = float(-np.mean(np.log(p_true)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)
