"""Unit and integration tests for image forensics models, real-data training loop, resume, and export."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from veritas.models.image_forensics import (
    CompactDepthwiseImageCNN,
    MultiBranchImageCNN,
    build_image_model,
    load_image_detector,
)
from veritas.training.train_image import (
    RealImageDataset,
    check_manifest_disjoint,
    export_predictions,
    load_manifest_rows,
    train_one,
    tune_threshold_on_dev,
)


def _save_temp_jpeg(path: Path, arr: np.ndarray, quality: int = 85) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="JPEG", quality=quality)
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_compact_depthwise_variants_and_factory():
    rgb = torch.randn(2, 3, 64, 64)
    fft = torch.randn(2, 1, 64, 64)
    hp = torch.randn(2, 3, 64, 64)

    for use_fft, use_hp in ((False, False), (True, False), (True, True)):
        m = build_image_model(
            {"arch": "depthwise", "use_fft": use_fft, "use_highpass": use_hp, "base_channels": 24}
        )
        assert isinstance(m, CompactDepthwiseImageCNN)
        out = m(rgb, fft if use_fft else None, hp if use_hp else None)
        assert out.shape == (2, 2)
        n_params = sum(p.numel() for p in m.parameters())
        assert n_params < 200_000, f"Too large: {n_params}"

    mb = build_image_model({"arch": "multibranch", "use_fft": True, "use_highpass": True})
    assert isinstance(mb, MultiBranchImageCNN)
    assert mb(rgb, fft, hp).shape == (2, 2)


def test_leakage_guard_rejects_overlap():
    rows = [
        {"id": "a", "split": "train", "groups": ["parent:1"], "sha256": "0" * 64},
        {"id": "b", "split": "test", "groups": ["parent:1"], "sha256": "1" * 64},
    ]
    with pytest.raises(ValueError, match="Cross-split leakage"):
        check_manifest_disjoint(rows)

    rows_hash = [
        {"id": "a", "split": "train", "groups": ["parent:1"], "sha256": "a" * 64},
        {"id": "b", "split": "dev", "groups": ["parent:2"], "sha256": "a" * 64},
    ]
    with pytest.raises(ValueError, match="Cross-split leakage"):
        check_manifest_disjoint(rows_hash)


def test_train_resume_calibrate_and_unlabeled_export(tmp_path: Path):
    rng = np.random.default_rng(123)
    manifest_rows = []
    idx = 0
    for split, per_cls in (("train", 8), ("dev", 4), ("calibration", 4), ("test", 4)):
        for lbl in ("camera", "synthetic"):
            for _ in range(per_cls):
                idx += 1
                arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
                if lbl == "synthetic":
                    arr[::2, ::2, :] = np.clip(arr[::2, ::2, :].astype(int) + 60, 0, 255).astype(np.uint8)
                rel = f"imgs/{split}/{idx:04d}.jpg"
                digest = _save_temp_jpeg(tmp_path / rel, arr)
                manifest_rows.append(
                    {
                        "id": f"t_{idx:04d}",
                        "task": "image",
                        "label": lbl,
                        "split": split,
                        "groups": [f"parent:t_{idx:04d}"],
                        "sha256": digest,
                        "source": "unit_test_tmp",
                        "rights": "test_only",
                        "kind": "real_benchmark",
                        "rel_path": rel,
                    }
                )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    # Ensure unlabeled dataset never exposes gold labels
    test_rows = [r for r in manifest_rows if r["split"] == "test"]
    ds_u = RealImageDataset(test_rows, tmp_path, input_size=32, unlabeled=True, verify_sha256=True)
    item = ds_u[0]
    assert "label" not in item
    assert item["rgb"].shape == (3, 32, 32)

    cfg = {
        "name": "dw_test",
        "arch": "depthwise",
        "use_fft": True,
        "use_highpass": True,
        "base_channels": 16,
        "dropout": 0.1,
        "input_size": 32,
        "lr": 0.005,
        "weight_decay": 0.0,
        "label_smoothing": 0.0,
        "augment": False,
    }
    out_dir = tmp_path / "run"
    r1 = train_one(
        manifest_path=manifest, data_root=tmp_path, out_dir=out_dir,
        config=cfg, seed=17, epochs=2, patience=3, batch_size=8, device_pref="cpu", use_lock=False,
    )
    assert r1["weights_changed"] is True
    assert r1["epochs_run"] == 2

    # Resume to epoch 4
    r2 = train_one(
        manifest_path=manifest, data_root=tmp_path, out_dir=out_dir,
        config=cfg, seed=17, epochs=4, patience=5, batch_size=8, device_pref="cpu", resume=True, use_lock=False,
    )
    assert r2["epochs_run"] == 4
    ckpt_path = out_dir / "model.pt"
    det = load_image_detector(ckpt_path, device="cpu")
    assert det.calibration_status == "calibrated"
    assert det.temperature > 0.0

    # Reload determinism check
    det2 = load_image_detector(ckpt_path, device="cpu")
    sample_arr = np.asarray(Image.open(tmp_path / test_rows[0]["rel_path"]).convert("RGB"))
    l1 = det.predict_logits(sample_arr)
    l2 = det2.predict_logits(sample_arr)
    assert np.max(np.abs(l1 - l2)) < 1e-6

    # Export predictions including a simulated corrupt file -> emitted as "error"
    corrupt_path = tmp_path / test_rows[0]["rel_path"]
    corrupt_path.write_bytes(b"not-a-valid-jpeg")
    pred_jsonl = tmp_path / "image-17.jsonl"
    exp = export_predictions(
        checkpoint_path=ckpt_path, manifest_path=manifest, data_root=tmp_path,
        out_jsonl=pred_jsonl, split="test", seed=17, device="cpu",
    )
    assert exp["n"] == 8
    assert exp["errors"] == 1
    lines = [json.loads(s) for s in pred_jsonl.read_text().splitlines() if s.strip()]
    assert len(lines) == 8
    assert lines[0]["prediction"] == "error"
    assert all(r["seed"] == 17 and r["model_id"] == r2["checkpoint_sha256"] for r in lines)


def test_tune_threshold_prefers_separation():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.35, 0.42, 0.55, 0.7, 0.9])
    t = tune_threshold_on_dev(labels, probs)
    assert 0.35 < t <= 0.42


def test_real_cifake_manifest_if_present():
    mpath = Path("datasets/image/cifake_benchmark_manifest.jsonl")
    if not mpath.exists():
        mpath = Path("product/datasets/image/cifake_benchmark_manifest.jsonl")
    if not mpath.exists():
        pytest.skip("CIFAKE manifest not prepared")
    rows = load_manifest_rows(mpath)
    check_manifest_disjoint(rows)
    assert len(rows) >= 1000
    test_rows = [r for r in rows if r["split"] == "test"]
    assert len(test_rows) >= 100
    cams = sum(1 for r in test_rows if r["label"] == "camera")
    syns = sum(1 for r in test_rows if r["label"] == "synthetic")
    assert cams >= 10 and syns >= 10
    # Spot check raw SHA-256 of 5 test files
    root = mpath.parent
    for r in test_rows[:5]:
        data = (root / r["rel_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["sha256"]
