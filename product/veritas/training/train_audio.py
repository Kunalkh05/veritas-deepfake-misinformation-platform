"""Real-data audio anti-spoofing training, calibration, evaluation, and robustness CLI.

Features:
- Real Dataset/DataLoader with standardized 16 kHz mono decoding (ffmpeg safe subprocess)
  and bounded on-disk feature caching for low-RAM (8 GiB MacBook M1) execution.
- Strict speaker/utterance/attack-family-disjoint split validation before training.
- Single-process training lock (``product/.cache/train.lock``) to prevent concurrent heavy runs.
- Deterministic seeding (17, 43, 89), checkpoint/resume, early stopping (patience 3, <=12 epochs).
- Temperature scaling ONLY on the disjoint ``calibration`` split.
- Threshold selection ONLY on the disjoint ``dev`` split.
- Full metrics (accuracy, per-class recall, macro F1, balanced accuracy, EER, ROC/PR-AUC,
  Brier, ECE, confusion matrix, majority baseline, cluster bootstrap CI).
- Acoustic robustness suite (noise, silence padding, gain shift, MP3/Opus re-encoding).
- Emits ``Veritas-Agent/BENCHMARK.md`` / ``score.py`` compliant prediction JSONL files.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from veritas.media.audio import decode_audio_bytes
from veritas.models.audio_forensics import (
    AUDIO_MODEL_LIMITATIONS,
    STANDARD_SAMPLE_RATE,
    AudioCNNDetectorAdapter,
    add_gaussian_noise,
    aggregate_chunk_logits,
    apply_gain_and_silence_pad,
    apply_waveform_augment,
    build_audio_model,
    extract_audio_features,
    load_audio_checkpoint,
    reencode_waveform_ffmpeg,
    slice_audio_chunks,
    spec_augment,
    standardize_audio,
)
from veritas.training.metrics import expected_calibration_error, safe_binary_auc, temperature_scale

LABEL_TO_IDX = {"bona_fide": 0, "spoof": 1}
IDX_TO_LABEL = {0: "bona_fide", 1: "spoof"}
PRODUCT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = PRODUCT_ROOT / ".cache" / "train.lock"
DEFAULT_CACHE_DIR = PRODUCT_ROOT / ".cache" / "audio_features"


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def process_lock(lock_path: Path = DEFAULT_LOCK_PATH, timeout_sec: float = 0.0) -> Iterator[None]:
    """Acquire an exclusive lockfile so heavy training never runs concurrently on 8 GiB RAM."""
    import fcntl

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+")
    deadline = time.monotonic() + timeout_sec
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                f.seek(0)
                f.truncate()
                f.write(json.dumps({"pid": os.getpid(), "task": "audio", "time": time.time()}) + "\n")
                f.flush()
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Training lock busy: {lock_path}")
                time.sleep(1.0)
        yield
    finally:
        if acquired:
            with contextlib.suppress(OSError):
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


def decode_audio_file_16k(path: Path, max_duration_sec: float = 30.0) -> tuple[np.ndarray, int]:
    """Decode audio file to standardized mono 16 kHz float32 waveform (fast WAV path + ffmpeg fallback)."""
    suffix = path.suffix.lower()
    if suffix == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                n_frames = min(wf.getnframes(), int(max_duration_sec * sr))
                raw = wf.readframes(n_frames)
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sw}")
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            return standardize_audio(arr, sr, target_sr=STANDARD_SAMPLE_RATE), STANDARD_SAMPLE_RATE
        except Exception:
            pass
    data = path.read_bytes()
    dec = decode_audio_bytes(data, sample_rate_hz=STANDARD_SAMPLE_RATE, max_duration_sec=max_duration_sec)
    return standardize_audio(dec.waveform, dec.sample_rate_hz, target_sr=STANDARD_SAMPLE_RATE), STANDARD_SAMPLE_RATE


def load_audio_items(items_path: Path, split: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with items_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("label") not in LABEL_TO_IDX:
                raise ValueError(f"Invalid audio label in {r.get('id')}: {r.get('label')}")
            if split is None or r.get("split") == split:
                rows.append(r)
    return rows


def verify_audio_splits_disjoint(rows: list[dict[str, Any]]) -> None:
    """Enforce zero cross-split overlap across SHA-256 hashes and every group key."""
    seen: dict[str, str] = {}
    for r in rows:
        sp = r["split"]
        keys = [f"hash:{r['sha256']}"] + [str(g) for g in r.get("groups", [])]
        for k in keys:
            prev = seen.get(k)
            if prev is not None and prev != sp:
                raise ValueError(f"Split leakage on {k!r}: appears in {prev!r} and {sp!r}")
            seen[k] = sp


def _feature_cache_key(feature_cfg: dict[str, Any], chunk_cfg: dict[str, Any], max_duration_sec: float) -> str:
    payload = json.dumps({"f": feature_cfg, "c": chunk_cfg, "d": max_duration_sec}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class AudioSpoofDataset(Dataset):
    """Memory-efficient audio dataset returning chunk-stacked features without leaking IDs/paths to models."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        feature_config: dict[str, Any],
        chunk_config: dict[str, Any] | None = None,
        train: bool = False,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        max_duration_sec: float = 12.0,
        spec_aug_prob: float = 0.0,
        waveform_aug_prob: float = 0.0,
        freq_mask_param: int = 6,
        time_mask_param: int = 12,
        seed: int = 17,
        base_dir: Path | None = None,
    ) -> None:
        self.items = items
        self.feature_config = dict(feature_config)
        self.chunk_config = dict(chunk_config or {"enabled": False})
        self.train = train
        self.max_duration_sec = max_duration_sec
        self.spec_aug_prob = spec_aug_prob
        self.waveform_aug_prob = float(waveform_aug_prob)
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.base_dir = base_dir
        self._rng = np.random.default_rng(seed)
        self._wav_cache_dir: Path | None = (cache_dir / "wav_16k_f16") if (cache_dir is not None and self.waveform_aug_prob > 0.0) else None
        if self._wav_cache_dir is not None:
            self._wav_cache_dir.mkdir(parents=True, exist_ok=True)
        self._shared_dir: Path | None = None
        if cache_dir is not None:
            ckey = _feature_cache_key(self.feature_config, self.chunk_config, max_duration_sec)
            self.cache_dir: Path | None = cache_dir / ckey
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            # Optional compact shared float16 master cache (mel, delta, linear) at 64x192
            if (
                int(self.feature_config.get("n_mels", 40)) == 64
                and int(self.feature_config.get("max_frames", 128)) == 192
                and self.chunk_config.get("enabled", False)
            ):
                self._shared_dir = cache_dir / "shared_64x192_f16"
        else:
            self.cache_dir = None

    def __len__(self) -> int:
        return len(self.items)

    def _resolve_path(self, item: dict[str, Any]) -> Path:
        p = Path(item["path"])
        if not p.is_absolute() and self.base_dir is not None:
            return self.base_dir / p
        return p

    def _load_features_and_weights(self, item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        sha = item["sha256"]
        if self._shared_dir is not None:
            spath = self._shared_dir / f"{sha[:24]}.npz"
            if spath.is_file():
                d = np.load(spath)
                f3 = d["feats"].astype(np.float32)
                w = d["weights"].astype(np.float32)
                ft = str(self.feature_config.get("feature_type", "log_mel"))
                if ft == "log_mel":
                    return f3[:, :1], w
                if ft == "log_mel_delta":
                    return f3[:, :2], w
                if ft == "dual_mel_linear":
                    return f3[:, [0, 2]], w
                if ft == "mel_delta_linear":
                    return f3, w
        if self.cache_dir is not None:
            cpath = self.cache_dir / f"{sha[:24]}.npz"
            if cpath.is_file():
                d = np.load(cpath)
                return d["feats"].astype(np.float32), d["weights"].astype(np.float32)

        wav, sr = decode_audio_file_16k(self._resolve_path(item), max_duration_sec=self.max_duration_sec)
        fcfg = self.feature_config
        ccfg = self.chunk_config
        if ccfg.get("enabled", False):
            chunks, weights = slice_audio_chunks(
                wav,
                sample_rate_hz=sr,
                chunk_sec=float(ccfg.get("chunk_sec", 3.0)),
                hop_sec=float(ccfg.get("hop_sec", 1.5)),
                max_chunks=int(ccfg.get("max_chunks", 6)),
            )
        else:
            chunks = [wav]
            weights = np.array([1.0], dtype=np.float32)

        feats = np.stack(
            [
                extract_audio_features(
                    c,
                    sr,
                    feature_type=str(fcfg.get("feature_type", "log_mel")),
                    n_mels=int(fcfg.get("n_mels", 40)),
                    max_frames=int(fcfg.get("max_frames", 128)),
                    n_fft=int(fcfg.get("n_fft", 512)),
                    hop_length=int(fcfg.get("hop_length", 160)),
                )
                for c in chunks
            ],
            axis=0,
        ).astype(np.float32)

        if self.cache_dir is not None:
            cpath = self.cache_dir / f"{sha[:24]}.npz"
            tmp = cpath.with_suffix(".tmp.npz")
            np.savez(tmp, feats=feats, weights=weights)
            os.replace(tmp, cpath)
        return feats, weights

    def _load_augmented_chunk_feature(self, item: dict[str, Any]) -> np.ndarray:
        sha = item["sha256"]
        wav: np.ndarray | None = None
        sr = STANDARD_SAMPLE_RATE
        if self._wav_cache_dir is not None:
            wpath = self._wav_cache_dir / f"{sha[:24]}.npy"
            if wpath.is_file():
                wav = np.load(wpath).astype(np.float32)
        if wav is None:
            wav, sr = decode_audio_file_16k(self._resolve_path(item), max_duration_sec=self.max_duration_sec)
            if self._wav_cache_dir is not None:
                wpath = self._wav_cache_dir / f"{sha[:24]}.npy"
                tmp = wpath.with_suffix(".tmp.npy")
                np.save(tmp, wav.astype(np.float16))
                os.replace(tmp, wpath)
        ccfg = self.chunk_config
        if ccfg.get("enabled", False):
            chunks, weights = slice_audio_chunks(
                wav,
                sample_rate_hz=sr,
                chunk_sec=float(ccfg.get("chunk_sec", 3.0)),
                hop_sec=float(ccfg.get("hop_sec", 1.5)),
                max_chunks=int(ccfg.get("max_chunks", 6)),
            )
            probs = weights / max(1e-8, float(weights.sum()))
            pick = int(self._rng.choice(len(chunks), p=probs))
            chunk = chunks[pick]
        else:
            chunk = wav
        chunk = apply_waveform_augment(chunk, rng=self._rng)
        fcfg = self.feature_config
        return extract_audio_features(
            chunk,
            sr,
            feature_type=str(fcfg.get("feature_type", "log_mel")),
            n_mels=int(fcfg.get("n_mels", 40)),
            max_frames=int(fcfg.get("max_frames", 128)),
            n_fft=int(fcfg.get("n_fft", 512)),
            hop_length=int(fcfg.get("hop_length", 160)),
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        if self.train and self.waveform_aug_prob > 0.0 and float(self._rng.random()) < self.waveform_aug_prob:
            x = self._load_augmented_chunk_feature(item)
        else:
            feats, weights = self._load_features_and_weights(item)
            if self.train:
                # Sample one chunk weighted gently toward higher energy during training
                if feats.shape[0] > 1:
                    probs = weights / max(1e-8, float(weights.sum()))
                    pick = int(self._rng.choice(feats.shape[0], p=probs))
                    x = feats[pick].copy()
                else:
                    x = feats[0].copy()
            else:
                return {
                    "x": torch.from_numpy(feats[0] if feats.shape[0] == 1 else feats),
                    "weights": torch.from_numpy(weights),
                    "y": LABEL_TO_IDX[item["label"]],
                    "idx": idx,
                }
        if self.train:
            if self.spec_aug_prob > 0.0 and float(self._rng.random()) < self.spec_aug_prob:
                x = spec_augment(
                    x,
                    freq_mask_param=self.freq_mask_param,
                    time_mask_param=self.time_mask_param,
                    rng=self._rng,
                )
            return {
                "x": torch.from_numpy(x),
                "y": LABEL_TO_IDX[item["label"]],
            }
        raise RuntimeError("Unreachable")


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(set(y_true.tolist())) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return round(float((fpr[i] + fnr[i]) / 2.0), 4)


def tune_threshold_on_dev(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Tune binary threshold strictly on dev probabilities (balanced acc + ordinary acc)."""
    best_t = 0.5
    best_key = (-1.0, -1.0, -abs(0.5 - 0.5))
    for t in np.linspace(0.15, 0.85, 71):
        preds = (probs >= t).astype(int)
        acc = float(np.mean(preds == y_true))
        bacc = float(balanced_accuracy_score(y_true, preds))
        # Prioritize ordinary accuracy when balanced accuracy stays strong, preferring 0.5 on ties
        key = (round(0.5 * acc + 0.5 * bacc, 6), round(acc, 6), -abs(float(t) - 0.5))
        if key > best_key:
            best_key = key
            best_t = float(t)
    return round(best_t, 4)


def compute_full_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    groups: list[str] | None = None,
    seed: int = 17,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    n = int(len(y_true))
    correct = int(np.sum(preds == y_true))
    counts = Counter(IDX_TO_LABEL[int(y)] for y in y_true)
    maj_count = max(counts.values()) if counts else 0
    recalls = {}
    conf: dict[str, dict[str, int]] = {}
    for c_idx, c_name in IDX_TO_LABEL.items():
        mask = y_true == c_idx
        a = int(mask.sum())
        recalls[c_name] = round(float(np.mean(preds[mask] == c_idx)), 4) if a else None
        row = Counter(IDX_TO_LABEL[int(p)] for p in preds[mask])
        conf[c_name] = {k: int(v) for k, v in row.items()}

    p = correct / max(1, n)
    z = 1.96
    q = 1.0 + z * z / max(1, n)
    mid = (p + z * z / (2.0 * max(1, n))) / q
    margin = z * math.sqrt(p * (1.0 - p) / max(1, n) + z * z / (4.0 * max(1, n) ** 2)) / q

    out: dict[str, Any] = {
        "n": n,
        "correct": correct,
        "accuracy": round(p, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4) if len(set(y_true.tolist())) == 2 else None,
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "majority_baseline": round(maj_count / max(1, n), 4),
        "class_counts": dict(counts),
        "recall": recalls,
        "confusion": conf,
        "threshold": threshold,
        "wilson95": [round(max(0.0, mid - margin), 4), round(min(1.0, mid + margin), 4)],
        "brier": round(float(np.mean((probs - y_true) ** 2)), 4),
        "ece": round(expected_calibration_error(y_true.tolist(), probs.tolist()), 4),
        "eer": compute_eer(y_true, probs),
    }
    out.update(safe_binary_auc(y_true.tolist(), probs.tolist()))
    if groups and len(groups) == n:
        uniq = sorted(set(groups))
        if len(uniq) >= 5:
            rng = np.random.default_rng(seed)
            by_g: dict[str, list[int]] = {}
            for i, g in enumerate(groups):
                by_g.setdefault(g, []).append(i)
            boot_accs = []
            for _ in range(400):
                chosen = rng.choice(uniq, size=len(uniq), replace=True)
                idxs = [i for g in chosen for i in by_g[g]]
                boot_accs.append(float(np.mean(preds[idxs] == y_true[idxs])))
            out["cluster_bootstrap95"] = [
                round(float(np.percentile(boot_accs, 2.5)), 4),
                round(float(np.percentile(boot_accs, 97.5)), 4),
            ]
    return out


def _probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(0.05, float(temperature))
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return (ex[:, 1] / ex.sum(axis=1)).astype(np.float64)


@torch.no_grad()
def predict_dataset_logits(
    model: nn.Module,
    dataset: AudioSpoofDataset,
    device: str,
    agg_strategy: str = "energy_weighted",
) -> tuple[np.ndarray, np.ndarray]:
    """Run utterance-level inference returning (N, 2) logits and (N,) integer labels."""
    model.eval()
    logits_list: list[np.ndarray] = []
    labels: list[int] = []
    for i in range(len(dataset)):
        sample = dataset[i]
        x = sample["x"]
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = x.to(device)
        chunk_logits = model(x).detach().cpu().numpy()
        w = sample["weights"].numpy()
        logits_list.append(aggregate_chunk_logits(chunk_logits, strategy=agg_strategy, weights=w))
        labels.append(int(sample["y"]))
    return np.stack(logits_list, axis=0), np.asarray(labels, dtype=np.int64)


def select_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def benchmark_device(arch: str = "dw_res_cnn", in_channels: int = 2, n_mels: int = 64, max_frames: int = 192) -> dict[str, Any]:
    """Quick synchronized CPU vs MPS step timing benchmark."""
    results: dict[str, Any] = {}
    devices = ["cpu"] + (["mps"] if hasattr(torch, "mps") and torch.backends.mps.is_available() else [])
    for dev in devices:
        set_deterministic(17)
        model = build_audio_model(arch, in_channels=in_channels).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randn(16, in_channels, n_mels, max_frames, device=dev)
        y = torch.randint(0, 2, (16,), device=dev)
        # Warmup
        for _ in range(2):
            opt.zero_grad()
            nn.CrossEntropyLoss()(model(x), y).backward()
            opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            opt.zero_grad()
            nn.CrossEntropyLoss()(model(x), y).backward()
            opt.step()
        if dev == "mps":
            torch.mps.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        n_params = sum(p.numel() for p in model.parameters())
        results[dev] = {"avg_step_ms": round(elapsed_ms, 2), "params": n_params}
    return results


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_predictions_jsonl(
    out_path: Path,
    items: list[dict[str, Any]],
    probs: np.ndarray,
    threshold: float,
    model_id: str,
    seed: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item, prob in zip(items, probs):
        pred_label = IDX_TO_LABEL[1 if float(prob) >= threshold else 0]
        lines.append(
            json.dumps(
                {
                    "id": item["id"],
                    "input_sha256": item["sha256"],
                    "model_id": model_id,
                    "seed": seed,
                    "prediction": pred_label,
                }
            )
        )
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)


def train_candidate(
    config: dict[str, Any],
    items_path: Path,
    out_dir: Path,
    *,
    seed: int = 17,
    device: str = "auto",
    resume: bool = True,
    max_epochs_override: int | None = None,
    use_lock: bool = True,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    base_dir: Path | None = None,
    eval_test: bool = True,
) -> dict[str, Any]:
    """Train one audio candidate with early stopping, checkpoint/resume, calibration, and test eval."""
    ctx = process_lock() if use_lock else contextlib.nullcontext()
    with ctx:
        set_deterministic(seed)
        dev = select_device(device)
        out_dir.mkdir(parents=True, exist_ok=True)

        all_items = load_audio_items(items_path)
        verify_audio_splits_disjoint(all_items)
        train_items = [r for r in all_items if r["split"] == "train"]
        dev_items = [r for r in all_items if r["split"] == "dev"]
        cal_items = [r for r in all_items if r["split"] == "calibration"]
        test_items = [r for r in all_items if r["split"] == "test"]
        ext_items = [r for r in all_items if r["split"] == "external"]
        if not train_items or not dev_items:
            raise ValueError("Need non-empty train and dev splits.")

        arch = str(config["arch"])
        model_kwargs = dict(config.get("model_kwargs") or {})
        feature_cfg = dict(config.get("feature_config") or {"feature_type": "log_mel", "n_mels": 40, "max_frames": 128})
        chunk_cfg = dict(config.get("chunk_config") or {"enabled": False})
        agg_strategy = str(chunk_cfg.get("aggregation", "energy_weighted"))
        max_duration_sec = float(config.get("max_duration_sec", 12.0))
        batch_size = int(config.get("batch_size", 16))
        lr = float(config.get("lr", 1e-3))
        weight_decay = float(config.get("weight_decay", 1e-4))
        max_epochs = min(12, int(max_epochs_override or config.get("max_epochs", 12)))
        patience = int(config.get("early_stop_patience", 3))
        spec_aug_prob = float(config.get("spec_aug_prob", 0.3))
        waveform_aug_prob = float(config.get("waveform_aug_prob", 0.0))
        label_smoothing = float(config.get("label_smoothing", 0.0))

        train_ds = AudioSpoofDataset(
            train_items,
            feature_config=feature_cfg,
            chunk_config=chunk_cfg,
            train=True,
            cache_dir=cache_dir,
            max_duration_sec=max_duration_sec,
            spec_aug_prob=spec_aug_prob,
            waveform_aug_prob=waveform_aug_prob,
            freq_mask_param=int(config.get("freq_mask_param", 6)),
            time_mask_param=int(config.get("time_mask_param", 12)),
            seed=seed,
            base_dir=base_dir,
        )
        dev_ds = AudioSpoofDataset(
            dev_items, feature_config=feature_cfg, chunk_config=chunk_cfg,
            train=False, cache_dir=cache_dir, max_duration_sec=max_duration_sec, base_dir=base_dir,
        )
        cal_ds = AudioSpoofDataset(
            cal_items, feature_config=feature_cfg, chunk_config=chunk_cfg,
            train=False, cache_dir=cache_dir, max_duration_sec=max_duration_sec, base_dir=base_dir,
        ) if cal_items else None

        g_loader = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            generator=g_loader,
            drop_last=False,
        )

        # Class weights to protect minority class recall
        cnt = Counter(LABEL_TO_IDX[r["label"]] for r in train_items)
        total_tr = sum(cnt.values())
        if config.get("use_class_weights", True) and len(cnt) == 2:
            cw = torch.tensor([total_tr / (2.0 * cnt[0]), total_tr / (2.0 * cnt[1])], dtype=torch.float32, device=dev)
        else:
            cw = None

        model = build_audio_model(arch, **model_kwargs).to(dev)
        n_params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.05)
        loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)

        last_ckpt = out_dir / "last.pt"
        best_ckpt = out_dir / "best.pt"
        history: list[dict[str, Any]] = []
        start_epoch = 1
        best_score = -1.0
        best_epoch = 0
        no_improve = 0

        if resume and last_ckpt.is_file():
            state = torch.load(last_ckpt, map_location=dev, weights_only=False)
            model.load_state_dict(state["state_dict"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start_epoch = int(state["epoch"]) + 1
            best_score = float(state["best_score"])
            best_epoch = int(state["best_epoch"])
            no_improve = int(state["no_improve"])
            history = list(state.get("history", []))

        t_start = time.perf_counter()
        for epoch in range(start_epoch, max_epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            tr_loss = 0.0
            tr_n = 0
            for batch in train_loader:
                x = batch["x"].to(dev)
                y = batch["y"].to(dev)
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                tr_loss += float(loss.item()) * len(y)
                tr_n += len(y)
            scheduler.step()
            if dev == "mps":
                torch.mps.synchronize()

            dev_logits, dev_y = predict_dataset_logits(model, dev_ds, dev, agg_strategy=agg_strategy)
            dev_probs = _probs_from_logits(dev_logits, temperature=1.0)
            dev_m = compute_full_metrics(dev_y, dev_probs, threshold=0.5)
            # Selection score balances accuracy, balanced accuracy, and AUC
            auc_val = dev_m["roc_auc"] if dev_m["roc_auc"] is not None else dev_m["accuracy"]
            sel_score = 0.5 * dev_m["accuracy"] + 0.3 * (dev_m["balanced_accuracy"] or dev_m["accuracy"]) + 0.2 * auc_val

            rec = {
                "epoch": epoch,
                "train_loss": round(tr_loss / max(1, tr_n), 4),
                "dev_acc": dev_m["accuracy"],
                "dev_bacc": dev_m["balanced_accuracy"],
                "dev_f1": dev_m["macro_f1"],
                "dev_auc": dev_m["roc_auc"],
                "dev_eer": dev_m["eer"],
                "sel_score": round(sel_score, 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
                "elapsed_s": round(time.perf_counter() - t_ep, 2),
            }
            history.append(rec)

            improved = sel_score > best_score + 1e-4
            if improved:
                best_score = sel_score
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "arch": arch,
                        "model_kwargs": model_kwargs,
                        "feature_config": feature_cfg,
                        "chunk_config": chunk_cfg,
                        "name": str(config.get("name", f"veritas_{arch}")),
                        "revision": str(config.get("revision", "1.0.0")),
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_sel_score": best_score,
                        "is_fixture_model": False,
                    },
                    best_ckpt,
                )
            else:
                no_improve += 1

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                },
                last_ckpt,
            )
            print(
                f"[audio seed={seed} ep={epoch:02d}/{max_epochs}] "
                f"loss={rec['train_loss']:.4f} dev_acc={rec['dev_acc']:.4f} "
                f"dev_bacc={rec['dev_bacc']} dev_auc={rec['dev_auc']} "
                f"eer={rec['dev_eer']} dt={rec['elapsed_s']}s"
                + (" *" if improved else ""),
                flush=True,
            )
            if no_improve >= patience:
                print(f"[audio seed={seed}] early stopping at epoch {epoch} (best={best_epoch})", flush=True)
                break

        # Load best checkpoint for calibration (calibration split ONLY) & threshold (dev split ONLY)
        best_state = torch.load(best_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state["state_dict"])
        model.to(dev).eval()

        temperature = 1.0
        cal_status = "uncalibrated"
        if cal_ds is not None and len(cal_ds) >= 10:
            cal_logits, cal_y = predict_dataset_logits(model, cal_ds, dev, agg_strategy=agg_strategy)
            temperature = float(temperature_scale(cal_logits, cal_y))
            cal_status = "temperature_scaled"

        dev_logits, dev_y = predict_dataset_logits(model, dev_ds, dev, agg_strategy=agg_strategy)
        dev_cal_probs = _probs_from_logits(dev_logits, temperature=temperature)
        threshold = tune_threshold_on_dev(dev_y, dev_cal_probs)
        dev_groups = [r["groups"][0] for r in dev_items]
        dev_metrics = compute_full_metrics(dev_y, dev_cal_probs, threshold=threshold, groups=dev_groups, seed=seed)

        # Save final frozen checkpoint
        best_state.update(
            {
                "threshold": threshold,
                "temperature": temperature,
                "calibration_status": cal_status,
                "training_metadata": {
                    "config_name": config.get("name"),
                    "arch": arch,
                    "seed": seed,
                    "device": dev,
                    "params": n_params,
                    "train_n": len(train_items),
                    "dev_n": len(dev_items),
                    "cal_n": len(cal_items),
                    "best_epoch": best_epoch,
                    "total_train_s": round(time.perf_counter() - t_start, 2),
                    "limitations": list(AUDIO_MODEL_LIMITATIONS),
                },
            }
        )
        final_ckpt = out_dir / f"model_seed{seed}.pt"
        tmp_ckpt = final_ckpt.with_suffix(".tmp.pt")
        torch.save(best_state, tmp_ckpt)
        os.replace(tmp_ckpt, final_ckpt)
        model_sha = sha256_file(final_ckpt)

        summary: dict[str, Any] = {
            "config_name": config.get("name"),
            "arch": arch,
            "seed": seed,
            "device": dev,
            "params": n_params,
            "checkpoint": str(final_ckpt),
            "checkpoint_sha256": model_sha,
            "checkpoint_bytes": final_ckpt.stat().st_size,
            "temperature": temperature,
            "calibration_status": cal_status,
            "threshold": threshold,
            "best_epoch": best_epoch,
            "history": history,
            "dev": dev_metrics,
        }

        if cal_ds is not None and len(cal_ds) > 0:
            cal_probs = _probs_from_logits(cal_logits, temperature=temperature)
            summary["calibration"] = compute_full_metrics(cal_y, cal_probs, threshold=threshold)

        # Held-out test / external evaluation (ONLY when explicitly enabled; never tuned on!)
        if eval_test and test_items:
            test_ds = AudioSpoofDataset(
                test_items, feature_config=feature_cfg, chunk_config=chunk_cfg,
                train=False, cache_dir=cache_dir, max_duration_sec=max_duration_sec, base_dir=base_dir,
            )
            test_logits, test_y = predict_dataset_logits(model, test_ds, dev, agg_strategy=agg_strategy)
            test_probs = _probs_from_logits(test_logits, temperature=temperature)
            test_groups = [r["groups"][0] for r in test_items]
            summary["test"] = compute_full_metrics(test_y, test_probs, threshold=threshold, groups=test_groups, seed=seed)
            _write_predictions_jsonl(
                out_dir / f"audio-{seed}.jsonl",
                test_items,
                test_probs,
                threshold=threshold,
                model_id=model_sha,
                seed=seed,
            )

        if eval_test and ext_items:
            ext_ds = AudioSpoofDataset(
                ext_items, feature_config=feature_cfg, chunk_config=chunk_cfg,
                train=False, cache_dir=cache_dir, max_duration_sec=max_duration_sec, base_dir=base_dir,
            )
            ext_logits, ext_y = predict_dataset_logits(model, ext_ds, dev, agg_strategy=agg_strategy)
            ext_probs = _probs_from_logits(ext_logits, temperature=temperature)
            ext_groups = [r["groups"][0] for r in ext_items]
            summary["external"] = compute_full_metrics(ext_y, ext_probs, threshold=threshold, groups=ext_groups, seed=seed)

        _atomic_write_json(out_dir / f"summary_seed{seed}.json", summary)
        return summary


def evaluate_checkpoint(
    ckpt_path: Path,
    items_path: Path,
    *,
    split: str = "test",
    out_pred: Path | None = None,
    seed: int = 17,
    device: str = "cpu",
    max_duration_sec: float = 12.0,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    adapter = load_audio_checkpoint(ckpt_path, device=device)
    model_sha = sha256_file(ckpt_path)
    items = load_audio_items(items_path, split=split)
    probs = []
    ys = []
    for item in items:
        p = Path(item["path"])
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        wav, sr = decode_audio_file_16k(p, max_duration_sec=max_duration_sec)
        res = adapter.predict(wav, sr)
        score = res.calibrated_probability if res.calibrated_probability is not None else (res.raw_score or 0.5)
        probs.append(float(score))
        ys.append(LABEL_TO_IDX[item["label"]])
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.int64)
    if out_pred is not None:
        _write_predictions_jsonl(out_pred, items, probs_arr, adapter.threshold, model_sha, seed)
    groups = [r["groups"][0] for r in items]
    return compute_full_metrics(y_arr, probs_arr, threshold=adapter.threshold, groups=groups, seed=seed)


def evaluate_robustness(
    ckpt_path: Path,
    items_path: Path,
    *,
    split: str = "test",
    max_items: int = 160,
    seed: int = 17,
    device: str = "cpu",
    max_duration_sec: float = 12.0,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate trained checkpoint under clean, AWGN noise, silence pad, gain shift, and lossy codecs."""
    adapter = load_audio_checkpoint(ckpt_path, device=device)
    items = load_audio_items(items_path, split=split)
    rng = np.random.default_rng(seed)
    if len(items) > max_items:
        # Stratified sample preserving class balance
        by_c = {
            "bona_fide": [r for r in items if r["label"] == "bona_fide"],
            "spoof": [r for r in items if r["label"] == "spoof"],
        }
        half = max_items // 2
        chosen: list[dict[str, Any]] = []
        for cls_rows in by_c.values():
            idx = rng.choice(len(cls_rows), size=min(half, len(cls_rows)), replace=False)
            chosen.extend(cls_rows[int(i)] for i in sorted(idx))
        items = chosen

    wavs = []
    ys = []
    for item in items:
        p = Path(item["path"])
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        w, sr = decode_audio_file_16k(p, max_duration_sec=max_duration_sec)
        wavs.append((w, sr))
        ys.append(LABEL_TO_IDX[item["label"]])
    y_arr = np.asarray(ys, dtype=np.int64)

    def _run_condition(name: str, transform) -> dict[str, Any]:
        scores = []
        errors = 0
        for w, sr in wavs:
            try:
                wt = transform(w, sr)
                out = adapter.predict(wt, sr)
                sc = out.calibrated_probability if out.calibrated_probability is not None else (out.raw_score or 0.5)
                scores.append(float(sc))
            except Exception as exc:
                errors += 1
                if errors == 1:
                    first_err = str(exc)
                scores.append(float("nan"))
        if errors == len(wavs):
            return {"status": "unavailable", "error": first_err}
        valid = np.isfinite(scores)
        arr = np.asarray(scores, dtype=np.float64)
        res = compute_full_metrics(y_arr[valid], arr[valid], threshold=adapter.threshold)
        res["errors"] = errors
        res["condition"] = name
        return res

    conditions = {
        "clean": lambda w, sr: w,
        "noise_20db": lambda w, sr: add_gaussian_noise(w, 20.0, rng),
        "noise_10db": lambda w, sr: add_gaussian_noise(w, 10.0, rng),
        "silence_pad_0.5s": lambda w, sr: apply_gain_and_silence_pad(w, pad_lead_sec=0.5, pad_trail_sec=0.5, sample_rate_hz=sr),
        "gain_minus_12db": lambda w, sr: apply_gain_and_silence_pad(w, gain_db=-12.0, sample_rate_hz=sr),
        "mp3_64k": lambda w, sr: reencode_waveform_ffmpeg(w, sr, codec="libmp3lame", bitrate="64k"),
        "opus_32k": lambda w, sr: reencode_waveform_ffmpeg(w, sr, codec="libopus", bitrate="32k"),
    }
    results = {}
    for cname, fn in conditions.items():
        results[cname] = _run_condition(cname, fn)
    return results


def run_training(
    *,
    manifest_path: Path,
    out_dir: Path,
    epochs: int = 12,
    seed: int = 17,
    device: str = "auto",
    config_path: Path | None = None,
    resume: bool = True,
    use_lock: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Entrypoint matching ``veritas.cli._dispatch_real_trainer``."""
    cfg_p = config_path or (PRODUCT_ROOT / "configs" / "audio_c3_dual_spec.json")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    return train_candidate(
        cfg,
        manifest_path,
        out_dir,
        seed=seed,
        device=device,
        resume=resume,
        max_epochs_override=epochs,
        use_lock=use_lock,
        base_dir=base_dir,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Veritas audio anti-spoofing training & evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench-device", help="Benchmark CPU vs MPS step latency")
    p_bench.add_argument("--arch", default="dw_res_cnn")
    p_bench.add_argument("--in-channels", type=int, default=2)
    p_bench.add_argument("--n-mels", type=int, default=64)
    p_bench.add_argument("--max-frames", type=int, default=192)

    p_train = sub.add_parser("train", help="Train one audio candidate config")
    p_train.add_argument("--config", type=Path, required=True)
    p_train.add_argument("--items", type=Path, required=True)
    p_train.add_argument("--out-dir", type=Path, required=True)
    p_train.add_argument("--seed", type=int, default=17)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--no-resume", action="store_true")
    p_train.add_argument("--no-lock", action="store_true")
    p_train.add_argument("--max-epochs", type=int, default=None)
    p_train.add_argument("--base-dir", type=Path, default=None)
    p_train.add_argument("--hide-test", action="store_true", help="Hide test/external splits during dev candidate selection")

    p_eval = sub.add_parser("evaluate", help="Evaluate checkpoint on a split")
    p_eval.add_argument("--checkpoint", type=Path, required=True)
    p_eval.add_argument("--items", type=Path, required=True)
    p_eval.add_argument("--split", default="test")
    p_eval.add_argument("--out-pred", type=Path, default=None)
    p_eval.add_argument("--seed", type=int, default=17)
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--base-dir", type=Path, default=None)

    p_rob = sub.add_parser("robustness", help="Run acoustic perturbation robustness suite")
    p_rob.add_argument("--checkpoint", type=Path, required=True)
    p_rob.add_argument("--items", type=Path, required=True)
    p_rob.add_argument("--split", default="test")
    p_rob.add_argument("--max-items", type=int, default=160)
    p_rob.add_argument("--seed", type=int, default=17)
    p_rob.add_argument("--out", type=Path, default=None)
    p_rob.add_argument("--base-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "bench-device":
        print(json.dumps(benchmark_device(args.arch, args.in_channels, args.n_mels, args.max_frames), indent=2))
        return 0
    if args.cmd == "train":
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        res = train_candidate(
            cfg,
            args.items,
            args.out_dir,
            seed=args.seed,
            device=args.device,
            resume=not args.no_resume,
            max_epochs_override=args.max_epochs,
            use_lock=not args.no_lock,
            base_dir=args.base_dir,
            eval_test=not args.hide_test,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
        return 0
    if args.cmd == "evaluate":
        res = evaluate_checkpoint(
            args.checkpoint,
            args.items,
            split=args.split,
            out_pred=args.out_pred,
            seed=args.seed,
            device=args.device,
            base_dir=args.base_dir,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "robustness":
        res = evaluate_robustness(
            args.checkpoint,
            args.items,
            split=args.split,
            max_items=args.max_items,
            seed=args.seed,
            base_dir=args.base_dir,
        )
        if args.out is not None:
            _atomic_write_json(args.out, res)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
