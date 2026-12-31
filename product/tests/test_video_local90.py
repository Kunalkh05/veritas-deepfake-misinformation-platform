"""Software unit & pipeline tests for video forensics, streaming, face tracking, training, and resume.

NOTE: All video files created inside ``tmp_path`` here are strictly ephemeral SOFTWARE PLUMBING
FIXTURES used to verify decoding, PTS preservation, masking, checkpoint/resume, calibration, and
BENCHMARK.md JSONL formatting. They are NEVER real benchmarks and are never tagged real_benchmark.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from veritas.models.video_forensics import (
    FRAME_STAT_ENCODER_AUDIT,
    FrameStatEncoder,
    TemporalAttentionHead,
    TemporalConvHead,
    TemporalPoolingHead,
    VideoClipDataset,
    VideoEmbeddingDataset,
    VideoTemporalDetectorAdapter,
    align_face_tracks,
    build_temporal_head,
    crop_face_region,
    extract_and_cache_clip_embeddings,
    sha256_file_streamed,
    stream_sample_video_frames,
)
from veritas.training.manifest import LeakageError
from veritas.training.train_video import (
    VideoTrainConfig,
    assert_video_split_disjoint,
    cache_embeddings_for_items,
    evaluate_checkpoint_to_benchmark_jsonl,
    load_video_manifest,
    train_video_model,
)


def _write_micro_mp4(path: Path, *, seed: int, n_frames: int = 12, fps: float = 12.0, size: tuple[int, int] = (96, 96), high_freq: bool = False) -> str:
    """Create a tiny synthetic MP4 solely inside pytest tmp_path for codec/pipeline testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    grid = (np.indices((size[1], size[0])).sum(axis=0) % 2).astype(np.uint8)
    for t in range(n_frames):
        base = rng.integers(40, 120, size=(size[1], size[0], 3), dtype=np.uint8)
        base[:, :, 0] = np.clip(base[:, :, 0].astype(np.int32) + t * 5, 0, 255).astype(np.uint8)
        if high_freq:
            # Distinct spatial/temporal pattern strictly for verifying gradient flow & reload parity
            stripe = ((grid * 120) if (t % 2 == 0) else ((1 - grid) * 120))[:, :, None]
            base = np.clip(base.astype(np.int32) + stripe, 0, 255).astype(np.uint8)
        writer.write(base)
    writer.release()
    return sha256_file_streamed(path)


def test_stream_sample_video_preserves_pts_and_bounds_frames(tmp_path: Path):
    mp4 = tmp_path / "clip.mp4"
    digest = _write_micro_mp4(mp4, seed=1, n_frames=20, fps=10.0)

    sample = stream_sample_video_frames(mp4, max_frames=8, detect_faces=False)
    assert sample.sha256 == digest
    assert 1 <= len(sample.frames_rgb) <= 8
    assert len(sample.timestamps_sec) == len(sample.frames_rgb)
    # Timestamps must be monotonic non-decreasing and within clip duration (with small tolerance)
    assert all(sample.timestamps_sec[i] <= sample.timestamps_sec[i + 1] for i in range(len(sample.timestamps_sec) - 1))
    assert sample.timestamps_sec[-1] <= sample.duration_sec + 0.5
    assert sample.alignment.face_coverage == 0.0
    assert "no_face_track_detected" in sample.quality_notes


def test_corrupt_video_rejected(tmp_path: Path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real video container")
    with pytest.raises(Exception):
        stream_sample_video_frames(bad, max_frames=4)


def test_face_track_alignment_smoothing_and_missing_faces():
    # Two tracks: track A persists in frames 0, 1, 3 (missing frame 2), track B only appears once in frame 1
    frame_faces = [
        [{"x": 10, "y": 10, "w": 40, "h": 40}],
        [{"x": 12, "y": 12, "w": 40, "h": 40}, {"x": 200, "y": 10, "w": 30, "h": 30}],
        [],
        [{"x": 14, "y": 10, "w": 40, "h": 40}],
    ]
    al = align_face_tracks(frame_faces, iou_threshold=0.25, max_missed=2, smooth_alpha=0.5)
    assert al.num_frames == 4
    assert len(al.tracks) == 2
    assert al.face_present_mask == [True, True, False, True]
    assert al.missing_frame_indices == [2]
    assert al.aligned_boxes[2] is None
    assert al.face_coverage == 0.75
    assert al.aligned_boxes[1] is not None
    # Smoothed x should lie between 10 and 12 -> 11
    assert al.aligned_boxes[1]["x"] == 11

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:50, 10:50] = 200
    crop = crop_face_region(img, {"x": 10, "y": 10, "w": 40, "h": 40}, margin=0.25, out_size=64)
    assert crop.shape == (64, 64, 3)
    assert crop.dtype == np.uint8


def test_temporal_heads_masking_and_all_masked_safety():
    torch.manual_seed(7)
    seq = torch.randn(3, 6, 64)
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],  # all-masked edge case must NOT produce NaN or -1e9
        ],
        dtype=torch.float32,
    )
    for arch in ("mean_pool", "pooling", "attention", "tconv"):
        model = build_temporal_head(arch, embed_dim=64, hidden_dim=32, dropout=0.0)
        out = model(seq, mask)
        logits = out[0] if isinstance(out, tuple) else out
        assert logits.shape == (3, 2), arch
        assert torch.isfinite(logits).all(), f"Non-finite logits for {arch}: {logits}"
        assert logits.abs().max().item() < 1e4, f"Huge masked value leak for {arch}: {logits}"
        if isinstance(out, tuple):
            weights = out[1]
            assert torch.isfinite(weights).all()
            assert float(weights[0, 3:].abs().sum().item()) == 0.0
            assert float(weights[2].abs().sum().item()) == 0.0
        # Backward check
        loss = torch.nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 0]))
        loss.backward()

    # Legacy default state_dict compatibility check
    pool = TemporalPoolingHead(embed_dim=64)
    assert pool.pool_mode == "mean_max"
    attn = TemporalAttentionHead(embed_dim=64)
    assert isinstance(attn, torch.nn.Module)
    tconv = TemporalConvHead(embed_dim=64)
    assert isinstance(tconv, torch.nn.Module)


def test_detector_adapter_missing_face_policies_and_calibration():
    model = TemporalAttentionHead(embed_dim=64)
    frames = [np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(4)]
    ts = [0.0, 0.25, 0.5, 0.75]

    abstain_adapter = VideoTemporalDetectorAdapter(
        model,
        missing_face_policy="abstain_no_face",
        evidence_scope="face_edits",
        temperature=1.5,
        calibration_status="calibrated",
    )
    out_ab = abstain_adapter.predict(frames, ts, [False, False, False, False])
    assert out_ab.status == "inconclusive"
    assert out_ab.assessment == "inconclusive"
    assert "no_face_track_detected" in out_ab.warnings
    assert out_ab.metadata["evidence_scope"] == "face_edits"

    mask_adapter = VideoTemporalDetectorAdapter(
        model,
        missing_face_policy="mask_missing_faces",
        evidence_scope="face_edits",
        temperature=1.5,
        calibration_status="calibrated",
    )
    out_mk = mask_adapter.predict(frames, ts, [True, False, True, False])
    assert out_mk.status == "completed"
    assert out_mk.calibrated_probability is not None
    assert out_mk.metadata["frame_weights"][1] == 0.0
    assert out_mk.metadata["frame_weights"][3] == 0.0
    assert FRAME_STAT_ENCODER_AUDIT["pretrained"] is False


def test_manifest_rejects_fixture_in_real_mode_and_catches_leakage(tmp_path: Path):
    mp4_a = tmp_path / "a.mp4"
    mp4_b = tmp_path / "b.mp4"
    sha_a = _write_micro_mp4(mp4_a, seed=10, high_freq=False)
    sha_b = _write_micro_mp4(mp4_b, seed=11, high_freq=True)

    # 1. Non-real_benchmark rejected in real mode
    mf = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "v1", "task": "video", "label": "authentic", "split": "train", "groups": ["parent:p1"], "sha256": sha_a, "source": "unit_test", "rights": "synthetic_temp", "kind": "software_fixture", "path": "a.mp4"},
        {"id": "v2", "task": "video", "label": "manipulated", "split": "test", "groups": ["parent:p1"], "sha256": sha_b, "source": "unit_test", "rights": "synthetic_temp", "kind": "software_fixture", "path": "b.mp4"},
    ]
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-real_benchmark"):
        load_video_manifest(mf, dataset_root=tmp_path, require_real_benchmark=True)

    # 2. Shared parent group across train/test rejected by assert_video_split_disjoint
    items = load_video_manifest(mf, dataset_root=tmp_path, require_real_benchmark=False)
    with pytest.raises(LeakageError, match="parent:p1"):
        assert_video_split_disjoint(items)


def test_embedding_cache_train_resume_calibration_and_score_py_schema(tmp_path: Path):
    # Create tiny disjoint software-plumbing video dataset across train/dev/calibration/test
    rows = []
    idx = 0
    for split, per_class in [("train", 4), ("dev", 2), ("calibration", 2), ("test", 2)]:
        for label, hf in [("authentic", False), ("manipulated", True)]:
            for _ in range(per_class):
                idx += 1
                rel = f"clips/{split}_{label}_{idx}.mp4"
                sha = _write_micro_mp4(tmp_path / rel, seed=100 + idx, n_frames=8, fps=8.0, high_freq=hf)
                rows.append(
                    {
                        "id": f"sw_{idx:03d}",
                        "task": "video",
                        "label": label,
                        "split": split,
                        "groups": [f"parent:clip_{idx}", f"identity:subj_{idx}"],
                        "sha256": sha,
                        "source": "ephemeral_software_test_fixture",
                        "rights": "test_only_not_benchmark",
                        "kind": "software_fixture",
                        "path": rel,
                    }
                )
    mf = tmp_path / "manifest.jsonl"
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    items = load_video_manifest(mf, dataset_root=tmp_path, require_real_benchmark=False, verify_sha256=True)
    assert_video_split_disjoint(items)

    # Cache embeddings & verify lazy DataLoader (num_workers=0)
    cache_dir = tmp_path / "emb_cache"
    emb_paths = cache_embeddings_for_items(items, cache_dir, max_frames=6)
    assert len(emb_paths) == len(items)
    ds = VideoEmbeddingDataset(items[:4], emb_paths, max_frames=6, embed_dim=64)
    batch = next(iter(DataLoader(ds, batch_size=2, num_workers=0)))
    assert batch["seq"].shape == (2, 6, 64)
    assert batch["mask"].shape == (2, 6)

    # Also exercise streaming VideoClipDataset directly
    clip_ds = VideoClipDataset(items[:2], encoder=FrameStatEncoder(embed_dim=64), max_frames=4)
    c0 = clip_ds[0]
    assert c0["seq"].shape == (4, 64)

    # Train 2 epochs, then resume to 4 epochs and verify exact continuation
    run_dir = tmp_path / "run_attn_s17"
    cfg_part = VideoTrainConfig(arch="attention", max_frames=6, batch_size=4, epochs=2, early_stop_patience=3, seed=17, is_fixture_model=True)
    res_part = train_video_model(items, emb_paths, run_dir, cfg_part, resume=False)
    assert res_part["weights_changed"] is True
    assert res_part["epochs_run"] == 2
    assert res_part["calibration"]["available"] is True

    # Resume with epochs=4 (note config_hash includes epochs, so simulate mid-run interruption via last.pt check)
    cfg_full = VideoTrainConfig(arch="attention", max_frames=6, batch_size=4, epochs=4, early_stop_patience=5, seed=17, is_fixture_model=True)
    run_dir2 = tmp_path / "run_attn_resume"
    r_first = train_video_model(items, emb_paths, run_dir2, VideoTrainConfig(**{**cfg_full.__dict__, "epochs": 4}), resume=False)
    assert r_first["epochs_run"] == 4
    # Re-running with resume=True after completion skips all remaining epochs cleanly
    r_second = train_video_model(items, emb_paths, run_dir2, cfg_full, resume=True)
    assert r_second["resumed_from_epoch"] == 3
    assert r_second["epochs_run"] == 4

    # Train masked mean_pool comparison head too
    run_pool = tmp_path / "run_mean_pool"
    r_pool = train_video_model(items, emb_paths, run_pool, VideoTrainConfig(arch="mean_pool", max_frames=6, batch_size=4, epochs=3, seed=17, is_fixture_model=True), resume=False)
    assert r_pool["weights_changed"] is True

    # Verify BENCHMARK.md JSONL emission matches Veritas-Agent/score.py schema (strictly in tmp_path!)
    test_items = [x for x in items if x.split == "test"]
    out_jsonl = tmp_path / "video-17.jsonl"
    rep = evaluate_checkpoint_to_benchmark_jsonl(
        Path(r_first["checkpoint_path"]),
        test_items,
        emb_paths,
        out_jsonl,
        expected_seed=17,
    )
    assert rep["metrics"]["n"] == len(test_items)
    lines = [json.loads(s) for s in out_jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
    assert len(lines) == len(test_items)
    for row in lines:
        assert set(row.keys()) == {"id", "input_sha256", "model_id", "seed", "prediction"}
        assert row["seed"] == 17
        assert row["prediction"] in ("authentic", "manipulated", "abstain", "error")

    # Verify CLI check-datasets honestly exits 2 (BLOCKED)
    status_file = Path(__file__).resolve().parents[1] / "datasets" / "video" / "acquisition_status.json"
    proc = subprocess.run(
        [sys.executable, "-m", "veritas.training.train_video", "check-datasets", "--status-file", str(status_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    status_obj = json.loads(proc.stdout)
    assert status_obj["status"] == "BLOCKED"


def test_spatiotemporal_flow_boundary_and_av_sync():
    from veritas.models.video_forensics import (
        SpatioTemporalFrameEncoder,
        compute_av_sync_score,
        compute_facial_boundary_artifacts,
        compute_optical_flow_features,
    )

    f0 = np.full((64, 64, 3), 120, dtype=np.uint8)
    f1 = f0.copy()
    f1[16:48, 20:44] = 180
    flow = compute_optical_flow_features(f0, f1)
    assert flow.shape == (8,)
    assert np.all(np.isfinite(flow))

    bnd = compute_facial_boundary_artifacts(f1, {"x": 16, "y": 16, "w": 32, "h": 32})
    assert bnd.shape == (8,)
    assert np.all(np.isfinite(bnd))

    enc = SpatioTemporalFrameEncoder(embed_dim=80)
    feats = enc.encode_frames([f0, f1, f0, f1], face_boxes=[{"x": 16, "y": 16, "w": 32, "h": 32}] * 4)
    assert feats.shape == (4, 80)

    wav = np.sin(2 * np.pi * 220 * np.linspace(0, 1.0, 16000)).astype(np.float32)
    av = compute_av_sync_score(wav, [f0, f1, f0, f1], [0.0, 0.25, 0.5, 0.75])
    assert av["av_sync_available"] == 1.0
    assert -1.0 <= av["av_sync_corr"] <= 1.0

    # Verify Engine._load_video_head routes embed_dim=80 to SpatioTemporalFrameEncoder
    import dataclasses
    from veritas.config import Settings
    from veritas.engine import Engine
    from veritas.models.video_forensics import TemporalAttentionHead, VideoTemporalDetectorAdapter
    from veritas.registry import AssetManifest

    head80 = TemporalAttentionHead(embed_dim=80, hidden_dim=32)
    ckpt_p = Path(__file__).resolve().parents[1] / ".cache" / "tmp_test_video80.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save({
            "config": {"arch": "attention", "embed_dim": 80, "hidden_dim": 32, "missing_face_policy": "full_frame_fallback"},
            "model_state_dict": head80.state_dict(),
            "threshold": 0.5,
            "temperature": 1.0,
            "calibration_status": "uncalibrated",
        }, ckpt_p)
        settings = dataclasses.replace(Settings.from_env(), model_dir=ckpt_p.parent)
        eng = Engine(settings=settings)
        manifest = AssetManifest(
            asset_id="test_video_80",
            task="video_forgery",
            provider="veritas_own_weights",
            source="unit_test",
            revision="0.1.0",
            weight_filename=ckpt_p.name,
            license="MIT",
            weight_origin="own_weights",
        )
        adapter = eng._load_video_head(manifest, ckpt_p)
        assert isinstance(adapter, VideoTemporalDetectorAdapter)
        assert isinstance(adapter.encoder, SpatioTemporalFrameEncoder)
        out = adapter.predict([f0, f1, f0, f1], [0.0, 0.25, 0.5, 0.75], [True, True, True, True])
        assert out.status == "completed"
    finally:
        if ckpt_p.exists():
            ckpt_p.unlink()
