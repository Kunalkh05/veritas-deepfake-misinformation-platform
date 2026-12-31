"""Real-data PyTorch training, calibration, threshold tuning, resume, and evaluation for image forensics.

Strictly honors Veritas-Agent/BENCHMARK.md and AGENT.md:
  - Single-process cooperative lock at product/.cache/train.lock (no concurrent heavy runs on 8 GiB RAM)
  - num_workers=0, small batches, MPS vs CPU benchmark with automatic CPU fallback
  - Matched JPEG/resize/crop transforms across classes (no format or filename shortcuts)
  - Temperature scaling fitted ONLY on disjoint calibration split
  - Threshold tuned ONLY on disjoint dev split
  - Test split strictly hidden during training and candidate selection
  - weights_only=True safe checkpoints with atomic save and --resume support
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
import random
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset

from veritas.models.image_forensics import (
    build_image_model,
    compute_highpass_residual,
    compute_log_fft_branch,
    load_image_detector,
)
from veritas.training.image_balance import source_weights
from veritas.training.metrics import (
    classification_summary,
    expected_calibration_error,
    latency_percentiles,
    temperature_scale,
)

LABEL_TO_IDX = {"camera": 0, "synthetic": 1}
IDX_TO_LABEL = {0: "camera", 1: "synthetic"}
PRODUCT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = PRODUCT_ROOT / ".cache" / "train.lock"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def param_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.named_parameters()):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def model_size_stats(model: nn.Module) -> dict[str, Any]:
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_buffers = sum(b.numel() for b in model.buffers())
    fp32_bytes = (n_params + n_buffers) * 4
    return {
        "params": n_params,
        "trainable_params": n_trainable,
        "buffers": n_buffers,
        "fp32_kb": round(fp32_bytes / 1024.0, 2),
    }


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns kilobytes.
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


@contextlib.contextmanager
def train_lock(lock_path: Path = DEFAULT_LOCK_PATH, timeout_sec: float = 1800.0) -> Iterator[None]:
    """Acquire exclusive cooperative lock so 8 GiB M1 never runs concurrent heavy training."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = lock_path.open("a+")
    deadline = time.monotonic() + timeout_sec
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                fd.seek(0)
                fd.truncate()
                fd.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S%z')} cmd={' '.join(sys.argv)}\n")
                fd.flush()
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for train lock: {lock_path}")
                time.sleep(2.0)
        yield
    finally:
        if acquired:
            try:
                fd.seek(0)
                fd.truncate()
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fd.close()


def select_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def benchmark_devices(config: dict[str, Any], *, batch_size: int = 32, steps: int = 6) -> dict[str, Any]:
    """Compare CPU vs MPS throughput on this machine with proper synchronization."""
    size = int(config.get("input_size", 64))
    results: dict[str, Any] = {}
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    for dev in devices:
        try:
            set_seed(17)
            m = build_image_model(config).to(dev).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()
            xr = torch.randn(batch_size, 3, size, size, device=dev)
            xf = torch.randn(batch_size, 1, size, size, device=dev)
            xh = torch.randn(batch_size, 3, size, size, device=dev)
            yy = torch.randint(0, 2, (batch_size,), device=dev)
            # Warmup
            loss_fn(m(xr, xf, xh), yy).backward()
            opt.step()
            opt.zero_grad()
            if dev == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                opt.zero_grad()
                loss = loss_fn(m(xr, xf, xh), yy)
                loss.backward()
                opt.step()
            if dev == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            results[dev] = {
                "steps": steps,
                "batch_size": batch_size,
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "img_per_sec": round((steps * batch_size) / max(elapsed, 1e-6), 1),
            }
        except Exception as exc:
            results[dev] = {"error": str(exc)}
    return results


def load_manifest_rows(manifest_path: Path, splits: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if splits is None or obj.get("split") in splits:
                rows.append(obj)
    return rows


def check_manifest_disjoint(rows: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for r in rows:
        sp = r["split"]
        for key in list(r.get("groups", [])) + [f"hash:{r['sha256']}"]:
            prev = seen.setdefault(key, sp)
            if prev != sp:
                raise ValueError(f"Cross-split leakage detected on {key}: {prev} vs {sp}")


def apply_jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), subsampling=2)
    buf.seek(0)
    with Image.open(buf) as reopened:
        return reopened.convert("RGB")


def apply_perturbation(img: Image.Image, perturbation: str, target_size: int) -> Image.Image:
    if perturbation == "clean":
        return img
    if perturbation == "jpeg_q60":
        return apply_jpeg_roundtrip(img, 60)
    if perturbation == "jpeg_q75":
        return apply_jpeg_roundtrip(img, 75)
    if perturbation == "jpeg_q90":
        return apply_jpeg_roundtrip(img, 90)
    if perturbation == "resize_down_24":
        small = img.resize((24, 24), Image.Resampling.BILINEAR)
        return small.resize((target_size, target_size), Image.Resampling.BILINEAR)
    if perturbation == "screenshot_sim":
        w, h = img.size
        down = img.resize((max(16, int(w * 0.8)), max(16, int(h * 0.8))), Image.Resampling.BILINEAR)
        blur = down.filter(ImageFilter.GaussianBlur(radius=0.5))
        return apply_jpeg_roundtrip(blur, 80)
    if perturbation == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=0.8))
    raise ValueError(f"Unknown perturbation: {perturbation}")


class RealImageDataset(Dataset):
    """Dataset reading real image bytes by manifest rel_path with matched class preprocessing.

    When unlabeled=True (used for final test prediction export), gold labels are never read or returned.
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        data_root: Path,
        *,
        input_size: int = 64,
        use_fft: bool = True,
        use_highpass: bool = True,
        augment: bool = False,
        scale_jitter_prob: float = 0.0,
        jpeg_match_quality: int | None = None,
        perturbation: str = "clean",
        unlabeled: bool = False,
        verify_sha256: bool = False,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.input_size = int(input_size)
        self.use_fft = bool(use_fft)
        self.use_highpass = bool(use_highpass)
        self.augment = bool(augment)
        self.scale_jitter_prob = float(scale_jitter_prob)
        self.jpeg_match_quality = jpeg_match_quality
        self.perturbation = perturbation
        self.unlabeled = bool(unlabeled)
        self.verify_sha256 = bool(verify_sha256)

    def __len__(self) -> int:
        return len(self.rows)

    def _transform(self, img: Image.Image) -> np.ndarray:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if self.augment:
            # Matched random horizontal flip
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # Matched random crop (85%-100% area)
            if random.random() < 0.5:
                w, h = img.size
                scale = random.uniform(0.85, 1.0)
                cw = max(8, int(round(w * scale)))
                ch = max(8, int(round(h * scale)))
                left = random.randint(0, max(0, w - cw))
                top = random.randint(0, max(0, h - ch))
                img = img.crop((left, top, left + cw, top + ch))
            # Matched random JPEG recompression
            if random.random() < 0.35:
                img = apply_jpeg_roundtrip(img, random.randint(65, 95))
            # Matched mild blur
            if random.random() < 0.1:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.5)))
            # Resolution-agnostic scale jitter to prevent 32x32 vs 256x256 shortcuts
            if self.scale_jitter_prob > 0.0 and random.random() < self.scale_jitter_prob:
                s = random.randint(28, max(32, self.input_size))
                img = img.resize((s, s), Image.Resampling.BILINEAR)
        if self.jpeg_match_quality is not None:
            img = apply_jpeg_roundtrip(img, self.jpeg_match_quality)
        if self.perturbation != "clean":
            img = apply_perturbation(img, self.perturbation, self.input_size)
        if img.size != (self.input_size, self.input_size):
            img = img.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        path = self.data_root / row["rel_path"]
        raw = path.read_bytes()
        digest = sha256_bytes(raw)
        if self.verify_sha256 and digest != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {row['id']}: {digest} != {row['sha256']}")
        with Image.open(io.BytesIO(raw)) as im:
            arr = self._transform(im)
        rgb = torch.from_numpy(np.transpose(arr.astype(np.float32) / 255.0, (2, 0, 1)))
        rgb = (rgb - 0.5) / 0.5
        if self.use_fft:
            fft = torch.from_numpy(compute_log_fft_branch(arr))
        else:
            fft = torch.zeros(1, self.input_size, self.input_size, dtype=torch.float32)
        if self.use_highpass:
            hp = torch.from_numpy(compute_highpass_residual(arr))
        else:
            hp = torch.zeros(3, self.input_size, self.input_size, dtype=torch.float32)

        sample: dict[str, Any] = {
            "id": row["id"],
            "sha256": digest,
            "rgb": rgb,
            "fft": fft,
            "hp": hp,
        }
        if not self.unlabeled:
            sample["label"] = LABEL_TO_IDX[row["label"]]
        return sample


def _eval_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_ids: list[str] = []
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            fft = batch["fft"].to(device)
            hp = batch["hp"].to(device)
            logits = model(rgb, fft, hp)
            all_logits.append(logits.detach().cpu().numpy())
            if "label" in batch:
                all_labels.append(batch["label"].numpy())
            all_ids.extend(batch["id"])
    logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.zeros((0, 2), dtype=np.float32)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
    return logits_np, labels_np, all_ids


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(1e-3, float(temperature))
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / ex.sum(axis=1, keepdims=True)


def _nll_np(probs: np.ndarray, labels: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1.0)
    return float(-np.mean(np.log(p_true)))


def _metrics_from_probs(labels: np.ndarray, probs_pos: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs_pos >= threshold).astype(np.int64)
    y_true = labels.tolist()
    y_pred = preds.tolist()
    summary = classification_summary(y_true, y_pred, probs_pos.tolist())
    n = len(y_true)
    hits = int(np.sum(preds == labels))
    acc = hits / max(1, n)
    tp = int(np.sum((labels == 1) & (preds == 1)))
    tn = int(np.sum((labels == 0) & (preds == 0)))
    fp = int(np.sum((labels == 0) & (preds == 1)))
    fn = int(np.sum((labels == 1) & (preds == 0)))
    rec0 = tn / max(1, tn + fp)
    rec1 = tp / max(1, tp + fn)
    summary.update(
        {
            "correct": hits,
            "accuracy": round(acc, 5),
            "balanced_accuracy": round(0.5 * (rec0 + rec1), 5),
            "recall_camera": round(rec0, 5),
            "recall_synthetic": round(rec1, 5),
            "threshold": round(float(threshold), 4),
            "confusion": {"camera": {"camera": tn, "synthetic": fp}, "synthetic": {"camera": fn, "synthetic": tp}},
        }
    )
    return summary


def tune_threshold_on_dev(labels: np.ndarray, probs_pos: np.ndarray) -> float:
    """Grid-search threshold ONLY on disjoint dev split, preferring balanced accuracy if tied."""
    best_t = 0.5
    best_key = (-1.0, -1.0, -abs(0.0))
    for t in np.linspace(0.25, 0.75, 101):
        preds = (probs_pos >= t).astype(np.int64)
        acc = float(np.mean(preds == labels))
        rec0 = float(np.mean(preds[labels == 0] == 0)) if np.any(labels == 0) else 0.0
        rec1 = float(np.mean(preds[labels == 1] == 1)) if np.any(labels == 1) else 0.0
        bal = 0.5 * (rec0 + rec1)
        min_rec = min(rec0, rec1)
        # Prefer ordinary accuracy (matching BENCHMARK.md), break ties by worst-class recall then proximity to 0.5.
        key = (round(acc, 6), round(min_rec, 6), -abs(float(t) - 0.5))
        if key > best_key:
            best_key = key
            best_t = float(t)
    return round(best_t, 4)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def train_one(
    *,
    manifest_path: Path,
    data_root: Path,
    out_dir: Path,
    config: dict[str, Any],
    seed: int,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 64,
    device_pref: str = "auto",
    resume: bool = False,
    jpeg_match_quality: int | None = None,
    use_lock: bool = True,
) -> dict[str, Any]:
    """Train one candidate config + seed on train, select checkpoint & threshold on dev, calibrate on calibration."""
    if epochs > 12:
        raise ValueError(f"Budget cap exceeded: epochs={epochs} > 12")

    ctx = train_lock(DEFAULT_LOCK_PATH) if use_lock else contextlib.nullcontext()
    with ctx:
        set_seed(seed)
        device = select_device(device_pref)
        t_start = time.perf_counter()

        all_rows = load_manifest_rows(manifest_path)
        check_manifest_disjoint(all_rows)
        # Strictly exclude test & external from training/selection/calibration!
        train_rows = [r for r in all_rows if r["split"] == "train"]
        dev_rows = [r for r in all_rows if r["split"] == "dev"]
        cal_rows = [r for r in all_rows if r["split"] == "calibration"]
        if not train_rows or not dev_rows or not cal_rows:
            raise ValueError("Manifest must contain non-empty train, dev, and calibration splits")

        input_size = int(config.get("input_size", 64))
        use_fft = bool(config.get("use_fft", True))
        use_highpass = bool(config.get("use_highpass", True))
        augment = bool(config.get("augment", True))
        lr = float(config.get("lr", 2e-3))
        weight_decay = float(config.get("weight_decay", 1e-4))
        label_smoothing = float(config.get("label_smoothing", 0.0))

        train_ds = RealImageDataset(
            train_rows, data_root, input_size=input_size, use_fft=use_fft,
            use_highpass=use_highpass, augment=augment,
            scale_jitter_prob=float(config.get("scale_jitter_prob", 0.0)),
            jpeg_match_quality=jpeg_match_quality,
        )
        dev_ds = RealImageDataset(
            dev_rows, data_root, input_size=input_size, use_fft=use_fft,
            use_highpass=use_highpass, augment=False, jpeg_match_quality=jpeg_match_quality,
        )
        cal_ds = RealImageDataset(
            cal_rows, data_root, input_size=input_size, use_fft=use_fft,
            use_highpass=use_highpass, augment=False, jpeg_match_quality=jpeg_match_quality,
        )

        # Keep every sample in each epoch. Only training contributes to source weights.
        weights = source_weights(train_rows) if config.get("balance_sources", False) else None
        gen = torch.Generator()
        gen.manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)
        dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cal_loader = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        model = build_image_model(config).to(device)
        init_h = param_hash(model)
        size_info = model_size_stats(model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loss_fn = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing, reduction="none" if weights is not None else "mean",
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        last_ckpt_path = out_dir / "last.pt"
        best_ckpt_path = out_dir / "best.pt"
        history: list[dict[str, Any]] = []
        start_epoch = 1
        best_dev_acc = -1.0
        best_dev_loss = math.inf
        best_epoch = 0
        no_improve = 0

        if resume and last_ckpt_path.exists():
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
            if bool(ckpt.get("config", {}).get("balance_sources", False)) != (weights is not None):
                raise ValueError("Cannot change source balancing while resuming a training run")
            model.load_state_dict(ckpt["state_dict"])
            opt.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_dev_acc = float(ckpt.get("best_dev_acc", -1.0))
            best_dev_loss = float(ckpt.get("best_dev_loss", math.inf))
            best_epoch = int(ckpt.get("best_epoch", 0))
            no_improve = int(ckpt.get("no_improve", 0))
            history = list(ckpt.get("history", []))

        for epoch in range(start_epoch, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            running_loss = 0.0
            n_seen = 0
            correct = 0
            for batch in train_loader:
                rgb = batch["rgb"].to(device)
                fft = batch["fft"].to(device)
                hp = batch["hp"].to(device)
                y = batch["label"].to(device)
                opt.zero_grad()
                logits = model(rgb, fft, hp)
                loss = loss_fn(logits, y)
                if weights is not None:
                    factors = loss.new_tensor([weights[key] for key in batch["id"]])
                    loss = (loss * factors).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                bs = y.size(0)
                running_loss += float(loss.item()) * bs
                n_seen += bs
                correct += int((logits.argmax(dim=1) == y).sum().item())
            scheduler.step()
            if device == "mps":
                torch.mps.synchronize()

            train_loss = running_loss / max(1, n_seen)
            train_acc = correct / max(1, n_seen)

            dev_logits, dev_labels, _ = _eval_logits(model, dev_loader, device)
            dev_probs = _softmax_np(dev_logits, temperature=1.0)
            dev_loss = _nll_np(dev_probs, dev_labels)
            dev_acc = float(np.mean(dev_probs.argmax(axis=1) == dev_labels))
            ep_ms = round((time.perf_counter() - ep_t0) * 1000.0, 1)

            row_log = {
                "epoch": epoch,
                "lr": round(float(opt.param_groups[0]["lr"]), 6),
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "dev_loss": round(dev_loss, 5),
                "dev_acc": round(dev_acc, 5),
                "epoch_ms": ep_ms,
            }
            history.append(row_log)
            print(
                f"[{config.get('name', config.get('arch'))} s={seed}] "
                f"ep={epoch:02d}/{epochs} tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} "
                f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f} ({ep_ms} ms)",
                flush=True,
            )

            improved = (dev_acc > best_dev_acc + 1e-6) or (
                abs(dev_acc - best_dev_acc) <= 1e-6 and dev_loss < best_dev_loss - 1e-5
            )
            if improved:
                best_dev_acc = dev_acc
                best_dev_loss = dev_loss
                best_epoch = epoch
                no_improve = 0
                _atomic_torch_save(
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": dict(config),
                        "seed": int(seed),
                        "epoch": epoch,
                        "is_fixture_model": False,
                        "calibration_status": "uncalibrated",
                        "temperature": 1.0,
                        "threshold": 0.5,
                    },
                    best_ckpt_path,
                )
            else:
                no_improve += 1

            _atomic_torch_save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state": opt.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "config": dict(config),
                    "seed": int(seed),
                    "epoch": epoch,
                    "best_dev_acc": best_dev_acc,
                    "best_dev_loss": best_dev_loss,
                    "best_epoch": best_epoch,
                    "no_improve": no_improve,
                    "history": history,
                    "is_fixture_model": False,
                },
                last_ckpt_path,
            )

            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_dev_acc={best_dev_acc:.4f})", flush=True)
                break

        # Reload best checkpoint on CPU for disjoint calibration and dev threshold tuning.
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
        best_model = build_image_model(config).to("cpu").eval()
        best_model.load_state_dict(best_ckpt["state_dict"])
        final_h = param_hash(best_model)

        cal_loader_cpu = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        dev_loader_cpu = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        cal_logits, cal_labels, _ = _eval_logits(best_model, cal_loader_cpu, "cpu")
        dev_logits, dev_labels, _ = _eval_logits(best_model, dev_loader_cpu, "cpu")

        raw_cal_probs = _softmax_np(cal_logits, temperature=1.0)
        temperature = temperature_scale(cal_logits, cal_labels)
        cal_probs = _softmax_np(cal_logits, temperature=temperature)

        dev_cal_probs = _softmax_np(dev_logits, temperature=temperature)
        threshold = tune_threshold_on_dev(dev_labels, dev_cal_probs[:, 1])

        # Save final calibrated weights_only=True checkpoint (NO optimizer state needed for inference).
        final_ckpt_path = out_dir / "model.pt"
        _atomic_torch_save(
            {
                "state_dict": best_model.state_dict(),
                "config": dict(config),
                "seed": int(seed),
                "epoch": best_epoch,
                "is_fixture_model": False,
                "calibration_status": "calibrated",
                "temperature": float(temperature),
                "threshold": float(threshold),
                "manifest_sha256": sha256_file(manifest_path),
            },
            final_ckpt_path,
        )
        ckpt_sha = sha256_file(final_ckpt_path)

        dev_metrics = _metrics_from_probs(dev_labels, dev_cal_probs[:, 1], threshold=threshold)
        dev_raw_metrics = _metrics_from_probs(dev_labels, _softmax_np(dev_logits, 1.0)[:, 1], threshold=0.5)
        cal_metrics_before = {
            "nll": round(_nll_np(raw_cal_probs, cal_labels), 5),
            "ece": round(expected_calibration_error(cal_labels.tolist(), raw_cal_probs[:, 1].tolist()), 5),
        }
        cal_metrics_after = {
            "nll": round(_nll_np(cal_probs, cal_labels), 5),
            "ece": round(expected_calibration_error(cal_labels.tolist(), cal_probs[:, 1].tolist()), 5),
            "temperature": temperature,
        }

        summary = {
            "candidate": config.get("name", config.get("arch")),
            "config": dict(config),
            "seed": int(seed),
            "device": device,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "init_param_hash": init_h,
            "best_param_hash": final_h,
            "weights_changed": init_h != final_h,
            "model_stats": size_info,
            "checkpoint_path": str(final_ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_bytes": final_ckpt_path.stat().st_size,
            "train_count": len(train_rows),
            "dev_count": len(dev_rows),
            "calibration_count": len(cal_rows),
            "majority_baseline_dev": round(
                max(Counter(r["label"] for r in dev_rows).values()) / max(1, len(dev_rows)), 5
            ),
            "dev_raw_t05": dev_raw_metrics,
            "dev_calibrated": dev_metrics,
            "calibration_before": cal_metrics_before,
            "calibration_after": cal_metrics_after,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "peak_rss_mb": peak_rss_mb(),
            "history": history,
        }
        _atomic_json_save(summary, out_dir / "summary.json")
        return summary


def export_predictions(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    data_root: Path,
    out_jsonl: Path,
    split: str = "test",
    seed: int,
    perturbation: str = "clean",
    jpeg_match_quality: int | None = None,
    device: str = "cpu",
    measure_latency: bool = True,
) -> dict[str, Any]:
    """Run unlabeled inference on split rows and write BENCHMARK.md-compatible JSONL predictions."""
    ckpt_sha = sha256_file(checkpoint_path)
    detector = load_image_detector(checkpoint_path, name="veritas_image_cnn", revision=ckpt_sha[:12], device=device)

    rows = load_manifest_rows(manifest_path, splits=(split,))
    # Strip labels BEFORE inference loop so gold labels are never accessible during prediction!
    unlabeled_rows = [
        {"id": r["id"], "rel_path": r["rel_path"], "sha256": r["sha256"]}
        for r in rows
    ]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    latencies_ms: list[float] = []
    pred_counts: Counter[str] = Counter()
    errors = 0

    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in unlabeled_rows:
            t0 = time.perf_counter()
            try:
                raw = (data_root / row["rel_path"]).read_bytes()
                in_sha = sha256_bytes(raw)
                if in_sha != row["sha256"]:
                    raise ValueError(f"input sha256 mismatch: {in_sha} != {row['sha256']}")
                with Image.open(io.BytesIO(raw)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    if jpeg_match_quality is not None:
                        im = apply_jpeg_roundtrip(im, jpeg_match_quality)
                    if perturbation != "clean":
                        im = apply_perturbation(im, perturbation, detector.input_size)
                    arr = np.asarray(im, dtype=np.uint8)
                out = detector.predict(arr)
                pred_label = "synthetic" if out.assessment == "manipulation_indicated" else "camera"
            except Exception:
                pred_label = "error"
                errors += 1
            if measure_latency:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_counts[pred_label] += 1
            rec = {
                "id": row["id"],
                "input_sha256": row["sha256"],
                "model_id": ckpt_sha,
                "seed": int(seed),
                "prediction": pred_label,
            }
            f.write(json.dumps(rec) + "\n")

    return {
        "split": split,
        "perturbation": perturbation,
        "seed": int(seed),
        "model_id": ckpt_sha,
        "n": len(unlabeled_rows),
        "errors": errors,
        "prediction_counts": dict(pred_counts),
        "latency": latency_percentiles(latencies_ms) if measure_latency else None,
        "out_jsonl": str(out_jsonl),
    }


def evaluate_external_or_robustness(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    data_root: Path,
    split: str = "external",
    perturbations: tuple[str, ...] = ("clean",),
    jpeg_match_quality: int | None = None,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint across perturbations and generator subgroups (separate from primary test)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = dict(ckpt.get("config", {}))
    temp = float(ckpt.get("temperature", 1.0))
    thresh = float(ckpt.get("threshold", 0.5))
    model = build_image_model(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    rows = load_manifest_rows(manifest_path, splits=(split,))
    results: dict[str, Any] = {}
    for pert in perturbations:
        ds = RealImageDataset(
            rows, data_root,
            input_size=int(cfg.get("input_size", 64)),
            use_fft=bool(cfg.get("use_fft", True)),
            use_highpass=bool(cfg.get("use_highpass", True)),
            augment=False,
            jpeg_match_quality=jpeg_match_quality,
            perturbation=pert,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        logits, labels, _ = _eval_logits(model, loader, device)
        probs = _softmax_np(logits, temperature=temp)[:, 1]
        overall = _metrics_from_probs(labels, probs, threshold=thresh)
        # Per-generator breakdown if metadata exists
        by_gen: dict[str, Any] = {}
        gen_groups: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            g = str(r.get("generator") or "unknown")
            gen_groups.setdefault(g, []).append(i)
        if len(gen_groups) > 1:
            for g, idxs in sorted(gen_groups.items()):
                gi = np.asarray(idxs, dtype=np.int64)
                preds = (probs[gi] >= thresh).astype(np.int64)
                by_gen[g] = {
                    "n": len(idxs),
                    "accuracy": round(float(np.mean(preds == labels[gi])), 5),
                    "mean_p_synthetic": round(float(np.mean(probs[gi])), 5),
                }
        results[pert] = {"overall": overall, "by_generator": by_gen}
    return {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "temperature": temp,
        "threshold": thresh,
        "results": results,
    }


def run_training(
    *,
    manifest_path: Path,
    out_dir: Path,
    epochs: int = 12,
    seed: int = 17,
    device: str = "auto",
    config_path: Path | None = None,
    candidate: str = "mb_rgb_fft_hp",
    patience: int = 3,
    batch_size: int = 64,
    resume: bool = False,
) -> dict[str, Any]:
    """CLI-compatible wrapper invoked by `veritas train --task image`."""
    cfg_file = config_path or (PRODUCT_ROOT / "configs" / "image_candidates.json")
    all_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    cfg = next(c for c in all_cfg["candidates"] if c["name"] == candidate)
    return train_one(
        manifest_path=manifest_path,
        data_root=manifest_path.parent,
        out_dir=out_dir,
        config=cfg,
        seed=seed,
        epochs=min(int(epochs), 12),
        patience=patience,
        batch_size=batch_size,
        device_pref=device,
        resume=resume,
        use_lock=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/calibrate/evaluate Veritas image forensics models.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench-device")
    p_bench.add_argument("--config", type=Path, required=True)
    p_bench.add_argument("--candidate", type=str, default=None)
    p_bench.add_argument("--batch-size", type=int, default=32)

    p_train = sub.add_parser("train")
    p_train.add_argument("--manifest", type=Path, required=True)
    p_train.add_argument("--data-root", type=Path, required=True)
    p_train.add_argument("--config", type=Path, required=True)
    p_train.add_argument("--candidate", type=str, required=True)
    p_train.add_argument("--out-dir", type=Path, required=True)
    p_train.add_argument("--seed", type=int, default=17)
    p_train.add_argument("--epochs", type=int, default=12)
    p_train.add_argument("--patience", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--device", type=str, default="auto")
    p_train.add_argument("--resume", action="store_true")
    p_train.add_argument("--jpeg-match-quality", type=int, default=None)
    p_train.add_argument("--no-lock", action="store_true")

    p_pred = sub.add_parser("predict-export")
    p_pred.add_argument("--checkpoint", type=Path, required=True)
    p_pred.add_argument("--manifest", type=Path, required=True)
    p_pred.add_argument("--data-root", type=Path, required=True)
    p_pred.add_argument("--out-jsonl", type=Path, required=True)
    p_pred.add_argument("--split", type=str, default="test")
    p_pred.add_argument("--seed", type=int, required=True)
    p_pred.add_argument("--perturbation", type=str, default="clean")
    p_pred.add_argument("--device", type=str, default="cpu")

    p_eval = sub.add_parser("eval-stress")
    p_eval.add_argument("--checkpoint", type=Path, required=True)
    p_eval.add_argument("--manifest", type=Path, required=True)
    p_eval.add_argument("--data-root", type=Path, required=True)
    p_eval.add_argument("--split", type=str, default="external")
    p_eval.add_argument("--perturbations", type=str, default="clean,jpeg_q60,jpeg_q75,resize_down_24,screenshot_sim")
    p_eval.add_argument("--out-json", type=Path, default=None)
    p_eval.add_argument("--device", type=str, default="cpu")

    args = parser.parse_args()

    if args.cmd == "bench-device":
        all_cfg = json.loads(args.config.read_text(encoding="utf-8"))
        cands = all_cfg["candidates"]
        cfg = next(c for c in cands if c["name"] == args.candidate) if args.candidate else cands[0]
        res = benchmark_devices(cfg, batch_size=args.batch_size)
        print(json.dumps({"candidate": cfg["name"], "devices": res}, indent=2))
        return

    if args.cmd == "train":
        all_cfg = json.loads(args.config.read_text(encoding="utf-8"))
        cfg = next(c for c in all_cfg["candidates"] if c["name"] == args.candidate)
        res = train_one(
            manifest_path=args.manifest,
            data_root=args.data_root,
            out_dir=args.out_dir,
            config=cfg,
            seed=args.seed,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            device_pref=args.device,
            resume=args.resume,
            jpeg_match_quality=args.jpeg_match_quality,
            use_lock=not args.no_lock,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
        return

    if args.cmd == "predict-export":
        res = export_predictions(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            data_root=args.data_root,
            out_jsonl=args.out_jsonl,
            split=args.split,
            seed=args.seed,
            perturbation=args.perturbation,
            device=args.device,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "eval-stress":
        perts = tuple(p.strip() for p in args.perturbations.split(",") if p.strip())
        res = evaluate_external_or_robustness(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            data_root=args.data_root,
            split=args.split,
            perturbations=perts,
            device=args.device,
        )
        text = json.dumps(res, indent=2)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
