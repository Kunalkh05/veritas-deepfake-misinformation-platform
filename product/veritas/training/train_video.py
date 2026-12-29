"""Real-video training, embedding caching, checkpoint/resume, calibration, and BENCHMARK.md evaluation.

Designed for Apple M1 (8 GiB RAM): lazy streaming decode, bounded frame count (default 16),
compact cached embeddings (.npz), num_workers=0 DataLoader, small batches, MPS-with-CPU fallback.

This module enforces strict honesty:
- Refuses to treat synthetic/fixture clips as real benchmarks.
- Never exposes test labels, source IDs, or filenames to models.
- Enforces clip, identity, parent-media, event, and content-hash disjoint splits.
- Fits temperature calibration ONLY on the disjoint ``calibration`` split.
- Tunes decision threshold ONLY on the ``dev`` split.
- Emits one clip-level decision per complete video in BENCHMARK.md JSONL format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from veritas.models.video_forensics import (
    FRAME_STAT_ENCODER_AUDIT,
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    VIDEO_LABELS,
    FrameStatEncoder,
    VideoEmbeddingDataset,
    VideoSampleItem,
    build_temporal_head,
    extract_and_cache_clip_embeddings,
    sha256_file_streamed,
)
from veritas.training.manifest import LeakageError
from veritas.training.metrics import (
    expected_calibration_error,
    safe_binary_auc,
    temperature_scale,
)

SEEDS_DEFAULT = (17, 43, 89)
VALID_BENCHMARK_SPLITS = ("train", "dev", "calibration", "test", "external")
SPLIT_ALIASES = {"val": "dev", "external_test": "external"}


# ---------------------------------------------------------------------------
# Determinism, device selection, hashing
# ---------------------------------------------------------------------------

def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


def select_device(preferred: str = "auto") -> torch.device:
    pref = preferred.strip().lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    # Default: CPU is often faster & safer for tiny (<50K param) temporal heads on M1 8 GiB,
    # while still supporting MPS benchmarking explicitly.
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        try:
            torch.mps.synchronize()
        except Exception:
            pass


def config_digest(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def model_param_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def split_manifest_digest(items: list[VideoSampleItem]) -> str:
    rows = sorted(f"{x.split}:{x.sample_id}:{x.sha256}:{x.label}" for x in items)
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Manifest loading & strict clip/identity-disjoint leakage validation
# ---------------------------------------------------------------------------

def load_video_manifest(
    manifest_path: Path,
    *,
    dataset_root: Path | None = None,
    require_real_benchmark: bool = True,
    verify_files_exist: bool = True,
    verify_sha256: bool = False,
) -> list[VideoSampleItem]:
    """Load video manifest in either BENCHMARK.md or veritas.training.manifest JSONL format."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Video manifest not found: {manifest_path}")
    root = dataset_root if dataset_root is not None else manifest_path.parent
    items: list[VideoSampleItem] = []
    seen_ids: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            sample_id = str(obj.get("id") or obj.get("sample_id") or "").strip()
            if not sample_id or sample_id in seen_ids:
                raise ValueError(f"Line {lineno}: missing or duplicate sample ID {sample_id!r}")
            seen_ids.add(sample_id)

            task = str(obj.get("task") or "video").strip().lower()
            if task != "video":
                continue

            split_raw = str(obj.get("split") or "").strip().lower()
            split = SPLIT_ALIASES.get(split_raw, split_raw)
            if split not in VALID_BENCHMARK_SPLITS:
                raise ValueError(f"Line {lineno}: invalid split {split_raw!r}")

            label = str(obj.get("label") or "").strip().lower()
            if label not in LABEL_TO_INDEX:
                raise ValueError(f"Line {lineno}: invalid video label {label!r}; expected {VIDEO_LABELS}")

            kind = str(obj.get("kind") or "real_benchmark").strip()
            if require_real_benchmark and kind != "real_benchmark":
                raise ValueError(
                    f"Line {lineno}: refusing non-real_benchmark item (kind={kind!r}) for real benchmark run"
                )

            rel_path = obj.get("path") or obj.get("video_path")
            if not rel_path:
                raise ValueError(f"Line {lineno}: missing video file 'path' field")
            vpath = Path(rel_path)
            if not vpath.is_absolute():
                vpath = (root / vpath).resolve()
            if verify_files_exist and not vpath.is_file():
                raise FileNotFoundError(f"Line {lineno}: video file missing: {vpath}")

            sha = str(obj.get("sha256") or obj.get("hash") or "").strip().lower()
            if len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
                if verify_files_exist:
                    sha = sha256_file_streamed(vpath)
                else:
                    raise ValueError(f"Line {lineno}: invalid sha256 {sha!r}")
            elif verify_sha256 and verify_files_exist:
                actual_sha = sha256_file_streamed(vpath)
                if actual_sha != sha:
                    raise ValueError(f"Line {lineno}: sha256 mismatch for {sample_id}: {actual_sha} != {sha}")

            groups_raw = obj.get("groups")
            groups: list[str] = []
            if isinstance(groups_raw, list):
                groups.extend(str(g).strip() for g in groups_raw if str(g).strip())
            for key in ("parent_media_id", "identity_group", "event_group", "translation_group", "source_group"):
                val = obj.get(key)
                if val and str(val).strip():
                    groups.append(f"{key}:{str(val).strip().lower()}")
            if not groups:
                raise ValueError(f"Line {lineno}: sample {sample_id} missing clip/identity group IDs")

            items.append(
                VideoSampleItem(
                    sample_id=sample_id,
                    path=vpath,
                    label=label,
                    sha256=sha,
                    split=split,
                    groups=sorted(set(groups)),
                    source=str(obj.get("source") or "").strip(),
                    rights=str(obj.get("rights") or obj.get("license") or "").strip(),
                    evidence_scope=str(obj.get("evidence_scope") or "unspecified").strip(),
                )
            )
    if not items:
        raise ValueError(f"No video records found in {manifest_path}")
    return items


def assert_video_split_disjoint(items: list[VideoSampleItem]) -> None:
    """Reject any cross-split overlap in clip hash or protected group keys."""
    seen: dict[str, str] = {}
    for item in items:
        keys = [f"hash:{item.sha256}"] + list(item.groups)
        for k in keys:
            norm = k.strip().lower()
            prev = seen.get(norm)
            if prev is not None and prev != item.split:
                raise LeakageError(
                    f"Video split leakage on {k!r}: sample {item.sample_id} in {item.split!r}, already in {prev!r}"
                )
            seen[norm] = item.split


# ---------------------------------------------------------------------------
# Embedding caching
# ---------------------------------------------------------------------------

def cache_embeddings_for_items(
    items: list[VideoSampleItem],
    cache_dir: Path,
    *,
    encoder: FrameStatEncoder | None = None,
    max_frames: int = 16,
    max_duration_sec: float = 60.0,
    crop_faces: bool = False,
    missing_face_policy: str = "full_frame_fallback",
) -> dict[str, Path]:
    """Extract and cache compact frame embeddings for every item (skips test if called separately)."""
    enc = encoder if encoder is not None else FrameStatEncoder(embed_dim=64)
    paths: dict[str, Path] = {}
    for item in items:
        paths[item.sample_id] = extract_and_cache_clip_embeddings(
            item.path,
            cache_dir,
            encoder=enc,
            max_frames=max_frames,
            max_duration_sec=max_duration_sec,
            crop_faces=crop_faces,
            missing_face_policy=missing_face_policy,
        )
    return paths


# ---------------------------------------------------------------------------
# Inference, calibration, threshold tuning, metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_loader_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []
    all_shas: list[str] = []
    all_face_cov: list[float] = []
    all_valid_counts: list[int] = []

    for batch in loader:
        seq = batch["seq"].to(device)
        mask = batch["mask"].to(device)
        out = model(seq, mask)
        logits = out[0] if isinstance(out, tuple) else out
        all_logits.append(logits.detach().cpu().numpy().astype(np.float64))
        all_labels.append(batch["label"].numpy().astype(np.int64))
        all_ids.extend(list(batch["sample_id"]))
        all_shas.extend(list(batch["sha256"]))
        fmask = batch["face_mask"].numpy()
        vmask = batch["mask"].numpy()
        for i in range(len(batch["sample_id"])):
            n_valid = int(np.sum(vmask[i] > 0))
            n_face = int(np.sum(fmask[i] > 0))
            all_valid_counts.append(n_valid)
            all_face_cov.append(round(n_face / max(1, n_valid), 4))

    logits_arr = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 2), dtype=np.float64)
    labels_arr = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
    return {
        "logits": logits_arr,
        "labels": labels_arr,
        "ids": all_ids,
        "sha256": all_shas,
        "face_coverage": all_face_cov,
        "valid_frames": all_valid_counts,
    }


def _softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if logits.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    scaled = logits / max(0.05, float(temperature))
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / ex.sum(axis=1, keepdims=True)


def tune_threshold_on_dev(
    probs_pos: np.ndarray,
    labels: np.ndarray,
    *,
    grid_points: int = 81,
) -> tuple[float, float]:
    """Select decision threshold strictly on dev probabilities to maximize accuracy, tie-break macro F1."""
    if len(labels) == 0:
        return 0.5, 0.0
    best_thr = 0.5
    best_key = (-1.0, -1.0, -abs(0.5 - 0.5))
    for thr in np.linspace(0.1, 0.9, grid_points):
        preds = (probs_pos >= thr).astype(np.int64)
        acc = float(np.mean(preds == labels))
        mf1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        key = (round(acc, 6), round(mf1, 6), -abs(float(thr) - 0.5))
        if key > best_key:
            best_key = key
            best_thr = float(thr)
    return round(best_thr, 4), round(best_key[0], 4)


def compute_clip_metrics(
    labels: np.ndarray,
    probs_pos: np.ndarray,
    threshold: float,
    *,
    valid_frames: list[int] | None = None,
    face_coverage: list[float] | None = None,
    abstain_no_frames: bool = True,
    abstain_no_face: bool = False,
) -> dict[str, Any]:
    n = int(len(labels))
    if n == 0:
        return {"n": 0, "accuracy": 0.0}

    preds_str: list[str] = []
    y_true_int: list[int] = [int(x) for x in labels]
    y_pred_int: list[int] = []
    abstentions = 0
    errors = 0
    correct = 0

    for i in range(n):
        vf = valid_frames[i] if valid_frames is not None else 1
        fc = face_coverage[i] if face_coverage is not None else 1.0
        if abstain_no_frames and vf == 0:
            pred_label = "abstain"
            abstentions += 1
            y_pred_int.append(-1)
        elif abstain_no_face and fc == 0.0:
            pred_label = "abstain"
            abstentions += 1
            y_pred_int.append(-1)
        else:
            p_idx = 1 if probs_pos[i] >= threshold else 0
            pred_label = INDEX_TO_LABEL[p_idx]
            y_pred_int.append(p_idx)
        preds_str.append(pred_label)
        if pred_label == INDEX_TO_LABEL[y_true_int[i]]:
            correct += 1

    # Full-denominator accuracy keeps abstentions and errors in denominator
    accuracy = correct / n
    counts = Counter(INDEX_TO_LABEL[y] for y in y_true_int)
    maj_acc = max(counts.values()) / n if counts else 0.0

    # Per-class recall & macro F1 over target classes (abstentions count as FN for their gold class)
    recall: dict[str, float | None] = {}
    f1s: list[float] = []
    confusion: dict[str, dict[str, int]] = {}
    for cls_name in VIDEO_LABELS:
        a = counts[cls_name]
        b = sum(1 for p in preds_str if p == cls_name)
        row = Counter(p for t, p in zip(y_true_int, preds_str) if INDEX_TO_LABEL[t] == cls_name)
        confusion[cls_name] = dict(row)
        recall[cls_name] = round(row[cls_name] / a, 4) if a else None
        if a > 0:
            f1s.append((2.0 * row[cls_name]) / (a + b) if (a + b) > 0 else 0.0)
    macro_f1 = round(sum(f1s) / len(VIDEO_LABELS), 4) if len(f1s) == len(VIDEO_LABELS) else 0.0
    valid_recalls = [v for v in recall.values() if v is not None]
    bal_acc = round(sum(valid_recalls) / len(valid_recalls), 4) if valid_recalls else 0.0

    # Calibration / ranking metrics over numeric probabilities
    brier = float(np.mean((probs_pos - labels.astype(np.float64)) ** 2))
    ece = expected_calibration_error(y_true_int, probs_pos.tolist())
    aucs = safe_binary_auc(y_true_int, probs_pos.tolist())

    return {
        "n": n,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "majority_baseline_accuracy": round(maj_acc, 4),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "class_counts": dict(counts),
        "recall": recall,
        "confusion": confusion,
        "abstentions": abstentions,
        "errors": errors,
        "coverage": round((n - abstentions - errors) / n, 4),
        "roc_auc": aucs["roc_auc"],
        "pr_auc": aucs["pr_auc"],
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Checkpoint save / load / atomic resume
# ---------------------------------------------------------------------------

def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


# ---------------------------------------------------------------------------
# Training pipeline with resume, calibration, and dev-only threshold tuning
# ---------------------------------------------------------------------------

@dataclass
class VideoTrainConfig:
    arch: str = "attention"  # mean_pool | pooling | attention | tconv
    embed_dim: int = 64
    hidden_dim: int = 32
    dropout: float = 0.1
    max_frames: int = 16
    batch_size: int = 8
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    early_stop_patience: int = 3
    frame_dropout: float = 0.1
    feature_noise_std: float = 0.01
    class_weight: bool = True
    seed: int = 17
    device: str = "cpu"
    missing_face_policy: str = "full_frame_fallback"
    evidence_scope: str = "unspecified"
    is_fixture_model: bool = False


def _build_class_weights(items: list[VideoSampleItem], device: torch.device) -> torch.Tensor | None:
    counts = Counter(LABEL_TO_INDEX[x.label] for x in items)
    if len(counts) < 2:
        return None
    total = sum(counts.values())
    weights = [total / (2.0 * max(1, counts.get(c, 0))) for c in (0, 1)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_video_model(
    items: list[VideoSampleItem],
    embedding_paths: dict[str, Path],
    out_dir: Path,
    cfg: VideoTrainConfig,
    *,
    resume: bool = True,
) -> dict[str, Any]:
    """Train one temporal head strictly on train/dev/calibration splits (NEVER reads test)."""
    assert_video_split_disjoint(items)

    # Strictly filter out test/external items before creating any DataLoader
    train_items = [x for x in items if x.split == "train"]
    dev_items = [x for x in items if x.split == "dev"]
    cal_items = [x for x in items if x.split == "calibration"]
    if not train_items or not dev_items:
        raise ValueError(f"Need non-empty train ({len(train_items)}) and dev ({len(dev_items)}) splits")

    non_test_digest = split_manifest_digest(train_items + dev_items + cal_items)
    cfg_dict = asdict(cfg)
    cfg_hash = config_digest(cfg_dict)
    set_deterministic(cfg.seed)
    device = select_device(cfg.device)

    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = out_dir / "last.pt"
    best_ckpt_path = out_dir / "best.pt"

    train_ds = VideoEmbeddingDataset(
        train_items,
        embedding_paths,
        max_frames=cfg.max_frames,
        embed_dim=cfg.embed_dim,
        training=True,
        frame_dropout=cfg.frame_dropout,
        feature_noise_std=cfg.feature_noise_std,
        seed=cfg.seed,
    )
    dev_ds = VideoEmbeddingDataset(
        dev_items,
        embedding_paths,
        max_frames=cfg.max_frames,
        embed_dim=cfg.embed_dim,
        training=False,
    )
    cal_ds = VideoEmbeddingDataset(
        cal_items,
        embedding_paths,
        max_frames=cfg.max_frames,
        embed_dim=cfg.embed_dim,
        training=False,
    )

    g = torch.Generator()
    g.manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, generator=g)
    dev_loader = DataLoader(dev_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    cal_loader = DataLoader(cal_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0) if cal_items else None

    model = build_temporal_head(
        cfg.arch,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    init_hash = model_param_sha256(model)[:16]
    cw = _build_class_weights(train_items, device) if cfg.class_weight else None
    loss_fn = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    start_epoch = 0
    best_dev_key = (-1.0, -math.inf)
    best_epoch = -1
    no_improve = 0
    history: list[dict[str, Any]] = []
    resumed_from: int | None = None

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        if ckpt.get("config_hash") != cfg_hash:
            raise ValueError(
                f"Resume config mismatch: checkpoint={ckpt.get('config_hash')} vs current={cfg_hash}"
            )
        if ckpt.get("split_digest") != non_test_digest:
            raise ValueError("Resume split_digest mismatch — dataset changed!")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_dev_key = tuple(ckpt["best_dev_key"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve = int(ckpt["no_improve"])
        history = list(ckpt.get("history", []))
        resumed_from = int(ckpt["epoch"])

    t0 = time.perf_counter()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            seq = batch["seq"].to(device)
            mask = batch["mask"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad()
            out = model(seq, mask)
            logits = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        sync_device(device)
        train_loss = total_loss / max(1, n_batches)

        # Evaluate on dev
        dev_out = predict_loader_logits(model, dev_loader, device)
        dev_probs = _softmax_probs(dev_out["logits"], temperature=1.0)
        dev_loss = float(
            nn.CrossEntropyLoss()(
                torch.from_numpy(dev_out["logits"]),
                torch.from_numpy(dev_out["labels"]),
            ).item()
        )
        dev_metrics = compute_clip_metrics(
            dev_out["labels"],
            dev_probs[:, 1],
            threshold=0.5,
            valid_frames=dev_out["valid_frames"],
            face_coverage=dev_out["face_coverage"],
            abstain_no_face=(cfg.missing_face_policy == "abstain_no_face"),
        )
        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "dev_loss": round(dev_loss, 5),
            "dev_accuracy": dev_metrics["accuracy"],
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_balanced_accuracy": dev_metrics["balanced_accuracy"],
        }
        history.append(rec)

        dev_key = (round(float(dev_metrics["macro_f1"]), 5), -round(dev_loss, 5))
        if dev_key > best_dev_key:
            best_dev_key = dev_key
            best_epoch = epoch
            no_improve = 0
            save_checkpoint_atomic(
                best_ckpt_path,
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg_dict,
                    "config_hash": cfg_hash,
                    "split_digest": non_test_digest,
                    "epoch": epoch,
                    "best_dev_key": list(best_dev_key),
                    "best_epoch": best_epoch,
                    "seed": cfg.seed,
                    "encoder_audit": FRAME_STAT_ENCODER_AUDIT,
                    "is_fixture_model": cfg.is_fixture_model,
                    "calibration_status": "uncalibrated",
                    "temperature": 1.0,
                    "threshold": 0.5,
                },
            )
        else:
            no_improve += 1

        save_checkpoint_atomic(
            last_ckpt_path,
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": cfg_dict,
                "config_hash": cfg_hash,
                "split_digest": non_test_digest,
                "epoch": epoch,
                "best_dev_key": list(best_dev_key),
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
                "seed": cfg.seed,
                "encoder_audit": FRAME_STAT_ENCODER_AUDIT,
                "is_fixture_model": cfg.is_fixture_model,
            },
        )
        if no_improve >= cfg.early_stop_patience:
            break

    elapsed_sec = round(time.perf_counter() - t0, 3)

    # Load best checkpoint for calibration (on calibration split) & threshold tuning (on dev split)
    best_ckpt = load_checkpoint(best_ckpt_path, map_location="cpu")
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device).eval()

    temperature = 1.0
    cal_status = "uncalibrated"
    cal_summary: dict[str, Any] = {"available": False}
    if cal_loader is not None and len(cal_items) >= 2:
        cal_out = predict_loader_logits(model, cal_loader, device)
        probs_before = _softmax_probs(cal_out["logits"], temperature=1.0)[:, 1]
        ece_before = expected_calibration_error(cal_out["labels"].tolist(), probs_before.tolist())
        brier_before = float(np.mean((probs_before - cal_out["labels"]) ** 2))
        if len(set(cal_out["labels"].tolist())) >= 2:
            temperature = float(temperature_scale(cal_out["logits"], cal_out["labels"]))
            cal_status = "calibrated"
        probs_after = _softmax_probs(cal_out["logits"], temperature=temperature)[:, 1]
        ece_after = expected_calibration_error(cal_out["labels"].tolist(), probs_after.tolist())
        brier_after = float(np.mean((probs_after - cal_out["labels"]) ** 2))
        cal_summary = {
            "available": True,
            "n_calibration": len(cal_items),
            "temperature": temperature,
            "calibration_status": cal_status,
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
        }

    dev_final_out = predict_loader_logits(model, dev_loader, device)
    dev_final_probs = _softmax_probs(dev_final_out["logits"], temperature=temperature)[:, 1]
    tuned_thr, tuned_dev_acc = tune_threshold_on_dev(dev_final_probs, dev_final_out["labels"])
    dev_final_metrics = compute_clip_metrics(
        dev_final_out["labels"],
        dev_final_probs,
        threshold=tuned_thr,
        valid_frames=dev_final_out["valid_frames"],
        face_coverage=dev_final_out["face_coverage"],
        abstain_no_face=(cfg.missing_face_policy == "abstain_no_face"),
    )

    # Persist calibrated threshold & metadata back into best.pt atomically
    trained_hash = model_param_sha256(model)[:16]
    best_ckpt["temperature"] = temperature
    best_ckpt["threshold"] = tuned_thr
    best_ckpt["calibration_status"] = cal_status
    best_ckpt["calibration_summary"] = cal_summary
    best_ckpt["dev_metrics"] = dev_final_metrics
    best_ckpt["trained_param_hash"] = trained_hash
    save_checkpoint_atomic(best_ckpt_path, best_ckpt)

    ckpt_sha256 = sha256_file_streamed(best_ckpt_path)
    summary = {
        "model_id": ckpt_sha256[:16],
        "checkpoint_path": str(best_ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "arch": cfg.arch,
        "seed": cfg.seed,
        "config": cfg_dict,
        "config_hash": cfg_hash,
        "split_digest_non_test": non_test_digest,
        "init_param_hash": init_hash,
        "trained_param_hash": trained_hash,
        "weights_changed": init_hash != trained_hash,
        "resumed_from_epoch": resumed_from,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_sec": elapsed_sec,
        "device": str(device),
        "train_size": len(train_items),
        "dev_size": len(dev_items),
        "calibration": cal_summary,
        "tuned_threshold": tuned_thr,
        "tuned_dev_accuracy": tuned_dev_acc,
        "dev_metrics": dev_final_metrics,
        "encoder_audit": FRAME_STAT_ENCODER_AUDIT,
        "evidence_scope": cfg.evidence_scope,
        "is_fixture_model": cfg.is_fixture_model,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Held-out evaluation & BENCHMARK.md JSONL prediction writer (separate step)
# ---------------------------------------------------------------------------

def evaluate_checkpoint_to_benchmark_jsonl(
    ckpt_path: Path,
    eval_items: list[VideoSampleItem],
    embedding_paths: dict[str, Path],
    out_jsonl: Path,
    *,
    expected_seed: int | None = None,
    device: str = "cpu",
    batch_size: int = 8,
    write_report_path: Path | None = None,
) -> dict[str, Any]:
    """Generate one clip-level prediction row per video item in BENCHMARK.md schema."""
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    cfg = ckpt["config"]
    seed = int(expected_seed if expected_seed is not None else ckpt["seed"])
    ckpt_sha = sha256_file_streamed(ckpt_path)
    model_id = ckpt_sha[:16]

    dev = select_device(device)
    model = build_temporal_head(
        cfg["arch"],
        embed_dim=int(cfg["embed_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    temperature = float(ckpt.get("temperature", 1.0))
    threshold = float(ckpt.get("threshold", 0.5))
    missing_policy = str(cfg.get("missing_face_policy", "full_frame_fallback"))

    ds = VideoEmbeddingDataset(
        eval_items,
        embedding_paths,
        max_frames=int(cfg["max_frames"]),
        embed_dim=int(cfg["embed_dim"]),
        training=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    out = predict_loader_logits(model, loader, dev)
    probs = _softmax_probs(out["logits"], temperature=temperature)[:, 1]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for i in range(len(eval_items)):
        vf = out["valid_frames"][i]
        fc = out["face_coverage"][i]
        if vf == 0 or (missing_policy == "abstain_no_face" and fc == 0.0):
            pred_label = "abstain"
        else:
            pred_label = INDEX_TO_LABEL[1 if probs[i] >= threshold else 0]
        rows.append(
            {
                "id": out["ids"][i],
                "input_sha256": out["sha256"][i],
                "model_id": model_id,
                "seed": seed,
                "prediction": pred_label,
            }
        )
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    metrics = compute_clip_metrics(
        out["labels"],
        probs,
        threshold=threshold,
        valid_frames=out["valid_frames"],
        face_coverage=out["face_coverage"],
        abstain_no_face=(missing_policy == "abstain_no_face"),
    )
    report = {
        "model_id": model_id,
        "checkpoint_sha256": ckpt_sha,
        "arch": cfg["arch"],
        "seed": seed,
        "temperature": temperature,
        "threshold": threshold,
        "calibration_status": ckpt.get("calibration_status", "uncalibrated"),
        "evidence_scope": cfg.get("evidence_scope", "unspecified"),
        "is_fixture_model": bool(ckpt.get("is_fixture_model", False)),
        "predictions_path": str(out_jsonl),
        "metrics": metrics,
    }
    if write_report_path is not None:
        write_report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

DEFAULT_STATUS_FILE = Path(__file__).resolve().parents[2] / "datasets" / "video" / "acquisition_status.json"


def run_training(
    *,
    manifest_path: Path,
    out_dir: Path,
    epochs: int = 12,
    seed: int = 17,
    device: str = "cpu",
    arch: str = "attention",
    max_frames: int = 16,
    batch_size: int = 8,
    cache_dir: Path | None = None,
    evidence_scope: str = "unspecified",
    missing_face_policy: str = "full_frame_fallback",
    crop_faces: bool = False,
    require_real_benchmark: bool = True,
) -> dict[str, Any]:
    """Entry point compatible with ``veritas.cli._dispatch_real_trainer``."""
    mpath = Path(manifest_path)
    out = Path(out_dir)
    cdir = Path(cache_dir) if cache_dir is not None else out / "embedding_cache"
    items = load_video_manifest(
        mpath,
        dataset_root=mpath.parent,
        require_real_benchmark=require_real_benchmark,
        verify_files_exist=True,
    )
    assert_video_split_disjoint(items)
    emb_paths = cache_embeddings_for_items(
        [x for x in items if x.split != "test"],
        cdir,
        max_frames=max_frames,
        crop_faces=crop_faces,
        missing_face_policy=missing_face_policy,
    )
    cfg = VideoTrainConfig(
        arch=arch,
        max_frames=max_frames,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
        device=device,
        missing_face_policy=missing_face_policy,
        evidence_scope=evidence_scope,
        is_fixture_model=not require_real_benchmark,
    )
    return train_video_model(items, emb_paths, out, cfg, resume=True)


def _cmd_check_datasets(args: argparse.Namespace) -> int:
    status_path = Path(args.status_file)
    if not status_path.exists():
        print(json.dumps({"status": "BLOCKED", "reason": "No acquisition_status.json found"}, indent=2))
        return 2
    data = json.loads(status_path.read_text(encoding="utf-8"))
    print(json.dumps(data, indent=2))
    return 0 if data.get("status") == "READY" else 2


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    items = load_video_manifest(
        Path(args.manifest),
        dataset_root=Path(args.root) if args.root else None,
        require_real_benchmark=not args.allow_software_fixture_smoke,
        verify_files_exist=not args.skip_file_check,
        verify_sha256=args.verify_sha256,
    )
    assert_video_split_disjoint(items)
    by_split = Counter(x.split for x in items)
    by_label = Counter((x.split, x.label) for x in items)
    print(
        json.dumps(
            {
                "status": "OK",
                "total": len(items),
                "split_counts": dict(by_split),
                "split_label_counts": {f"{s}:{l}": c for (s, l), c in sorted(by_label.items())},
                "split_digest": split_manifest_digest(items),
            },
            indent=2,
        )
    )
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    items = load_video_manifest(
        Path(args.manifest),
        dataset_root=Path(args.root) if args.root else None,
        require_real_benchmark=not args.allow_software_fixture_smoke,
        verify_files_exist=True,
    )
    assert_video_split_disjoint(items)
    paths = cache_embeddings_for_items(
        items,
        Path(args.cache_dir),
        max_frames=args.max_frames,
        max_duration_sec=args.max_duration_sec,
        crop_faces=args.crop_faces,
        missing_face_policy=args.missing_face_policy,
    )
    print(json.dumps({"cached": len(paths), "cache_dir": str(args.cache_dir)}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    if not args.manifest:
        print("BLOCKED: No real video manifest supplied.", file=sys.stderr)
        return 2
    items = load_video_manifest(
        Path(args.manifest),
        dataset_root=Path(args.root) if args.root else None,
        require_real_benchmark=not args.allow_software_fixture_smoke,
        verify_files_exist=True,
    )
    assert_video_split_disjoint(items)
    cache_dir = Path(args.cache_dir)
    emb_paths = cache_embeddings_for_items(
        [x for x in items if x.split != "test"],
        cache_dir,
        max_frames=args.max_frames,
        crop_faces=args.crop_faces,
        missing_face_policy=args.missing_face_policy,
    )
    cfg = VideoTrainConfig(
        arch=args.arch,
        max_frames=args.max_frames,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        early_stop_patience=args.patience,
        seed=args.seed,
        device=args.device,
        missing_face_policy=args.missing_face_policy,
        evidence_scope=args.evidence_scope,
        is_fixture_model=args.allow_software_fixture_smoke,
    )
    res = train_video_model(items, emb_paths, Path(args.out_dir), cfg, resume=not args.no_resume)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_predict_benchmark(args: argparse.Namespace) -> int:
    items = load_video_manifest(
        Path(args.manifest),
        dataset_root=Path(args.root) if args.root else None,
        require_real_benchmark=not args.allow_software_fixture_smoke,
        verify_files_exist=True,
    )
    test_items = [x for x in items if x.split == args.split]
    if not test_items:
        print(f"BLOCKED: No items in split {args.split!r}", file=sys.stderr)
        return 2
    emb_paths = cache_embeddings_for_items(
        test_items,
        Path(args.cache_dir),
        max_frames=args.max_frames,
        crop_faces=args.crop_faces,
        missing_face_policy=args.missing_face_policy,
    )
    rep = evaluate_checkpoint_to_benchmark_jsonl(
        Path(args.checkpoint),
        test_items,
        emb_paths,
        Path(args.out_jsonl),
        expected_seed=args.seed,
        device=args.device,
        write_report_path=Path(args.report_json) if args.report_json else None,
    )
    print(json.dumps(rep, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Veritas video forensics training & benchmark harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check-datasets", help="Print video dataset availability & blocker status")
    pc.add_argument("--status-file", default=str(DEFAULT_STATUS_FILE))
    pc.set_defaults(func=_cmd_check_datasets)

    pv = sub.add_parser("validate-manifest", help="Validate video manifest and cross-split leakage")
    pv.add_argument("--manifest", required=True)
    pv.add_argument("--root")
    pv.add_argument("--skip-file-check", action="store_true")
    pv.add_argument("--verify-sha256", action="store_true")
    pv.add_argument("--allow-software-fixture-smoke", action="store_true")
    pv.set_defaults(func=_cmd_validate_manifest)

    pa = sub.add_parser("cache-embeddings", help="Stream videos and cache bounded frame embeddings")
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--root")
    pa.add_argument("--cache-dir", required=True)
    pa.add_argument("--max-frames", type=int, default=16)
    pa.add_argument("--max-duration-sec", type=float, default=60.0)
    pa.add_argument("--crop-faces", action="store_true")
    pa.add_argument("--missing-face-policy", default="full_frame_fallback")
    pa.add_argument("--allow-software-fixture-smoke", action="store_true")
    pa.set_defaults(func=_cmd_cache)

    pt = sub.add_parser("train", help="Train a temporal head on cached embeddings with checkpoint/resume")
    pt.add_argument("--manifest", required=True)
    pt.add_argument("--root")
    pt.add_argument("--cache-dir", required=True)
    pt.add_argument("--out-dir", required=True)
    pt.add_argument("--arch", choices=("mean_pool", "pooling", "attention", "tconv"), default="attention")
    pt.add_argument("--max-frames", type=int, default=16)
    pt.add_argument("--batch-size", type=int, default=8)
    pt.add_argument("--lr", type=float, default=3e-3)
    pt.add_argument("--epochs", type=int, default=12)
    pt.add_argument("--patience", type=int, default=3)
    pt.add_argument("--seed", type=int, default=17)
    pt.add_argument("--device", default="cpu")
    pt.add_argument("--crop-faces", action="store_true")
    pt.add_argument("--missing-face-policy", default="full_frame_fallback")
    pt.add_argument("--evidence-scope", default="unspecified")
    pt.add_argument("--no-resume", action="store_true")
    pt.add_argument("--allow-software-fixture-smoke", action="store_true")
    pt.set_defaults(func=_cmd_train)

    pp = sub.add_parser("predict-benchmark", help="Evaluate checkpoint into BENCHMARK.md JSONL")
    pp.add_argument("--manifest", required=True)
    pp.add_argument("--root")
    pp.add_argument("--cache-dir", required=True)
    pp.add_argument("--checkpoint", required=True)
    pp.add_argument("--out-jsonl", required=True)
    pp.add_argument("--report-json")
    pp.add_argument("--split", default="test")
    pp.add_argument("--seed", type=int)
    pp.add_argument("--max-frames", type=int, default=16)
    pp.add_argument("--crop-faces", action="store_true")
    pp.add_argument("--missing-face-policy", default="full_frame_fallback")
    pp.add_argument("--device", default="cpu")
    pp.add_argument("--allow-software-fixture-smoke", action="store_true")
    pp.set_defaults(func=_cmd_predict_benchmark)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
