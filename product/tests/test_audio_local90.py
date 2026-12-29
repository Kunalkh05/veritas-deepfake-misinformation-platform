"""Tests for audio forensics models, standardized 16 kHz pipeline, leakage checks, calibration, and robustness."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from veritas.models.audio_forensics import (
    STANDARD_SAMPLE_RATE,
    AudioCNNDetectorAdapter,
    DepthwiseResidualAudioCNN,
    DualBranchAudioResNet,
    SpectrogramCNN,
    add_gaussian_noise,
    aggregate_chunk_logits,
    apply_gain_and_silence_pad,
    build_audio_model,
    compute_linear_log_power_spectrogram,
    compute_log_mel_spectrogram,
    extract_audio_features,
    load_audio_checkpoint,
    reencode_waveform_ffmpeg,
    resample_waveform,
    slice_audio_chunks,
    spec_augment,
    standardize_audio,
)
from veritas.training.train_audio import (
    sha256_file,
    train_candidate,
    verify_audio_splits_disjoint,
)


def _sine_wav(freq_hz: float, dur_sec: float = 1.5, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, dur_sec, int(dur_sec * sr), endpoint=False, dtype=np.float32)
    return (0.3 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _write_wav(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_standardize_and_resample_stereo_audio():
    t = np.linspace(0, 0.5, 24000, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=-1)
    out = standardize_audio(stereo, sample_rate_hz=48000, target_sr=STANDARD_SAMPLE_RATE)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert abs(out.size - 8000) <= 5
    # Empty waveform safe
    assert resample_waveform(np.zeros((0,), dtype=np.float32), 48000).size == 0


def test_feature_shapes_and_legacy_compat():
    wav = _sine_wav(440.0, dur_sec=2.0)
    mel = compute_log_mel_spectrogram(wav)
    assert mel.shape == (1, 40, 128)
    assert np.isfinite(mel).all()

    lps = compute_linear_log_power_spectrogram(wav, n_bins=64, max_frames=192)
    assert lps.shape == (1, 64, 192)

    assert extract_audio_features(wav, feature_type="log_mel", n_mels=64, max_frames=192).shape == (1, 64, 192)
    assert extract_audio_features(wav, feature_type="log_mel_delta", n_mels=64, max_frames=192).shape == (2, 64, 192)
    assert extract_audio_features(wav, feature_type="dual_mel_linear", n_mels=64, max_frames=192).shape == (2, 64, 192)
    f3 = extract_audio_features(wav, feature_type="mel_delta_linear", n_mels=64, max_frames=192)
    assert f3.shape == (3, 64, 192)

    aug = spec_augment(f3, freq_mask_param=6, time_mask_param=12, num_masks=2, rng=np.random.default_rng(7))
    assert aug.shape == f3.shape
    assert np.isfinite(aug).all()


def test_chunk_slicing_and_aggregation():
    wav = _sine_wav(300.0, dur_sec=7.0)
    chunks, weights = slice_audio_chunks(wav, sample_rate_hz=16000, chunk_sec=3.0, hop_sec=1.5, max_chunks=4)
    assert len(chunks) == 4
    assert all(c.size == 48000 for c in chunks)
    assert weights.shape == (4,)

    short_chunks, short_w = slice_audio_chunks(_sine_wav(300.0, dur_sec=0.4), chunk_sec=3.0)
    assert len(short_chunks) == 1
    assert short_chunks[0].size == 48000
    assert short_w.shape == (1,)

    logits = np.array([[1.0, -1.0], [0.5, 0.5], [-2.0, 2.0]], dtype=np.float32)
    assert aggregate_chunk_logits(logits, "mean").shape == (2,)
    assert aggregate_chunk_logits(logits, "energy_weighted", np.array([1.0, 0.0, 0.0])).tolist() == pytest.approx([1.0, -1.0])
    assert aggregate_chunk_logits(logits, "log_odds_mean").shape == (2,)
    assert aggregate_chunk_logits(logits, "max_spoof").tolist() == pytest.approx([-2.0, 2.0])


def test_model_architectures_and_adapter_calibration():
    x1 = torch.randn(2, 1, 40, 128)
    x2 = torch.randn(2, 2, 64, 192)
    x3 = torch.randn(2, 3, 64, 192)

    m1 = SpectrogramCNN()
    assert m1(x1).shape == (2, 2)

    m2 = DepthwiseResidualAudioCNN(in_channels=3, base_channels=16)
    assert m2(x3).shape == (2, 2)

    m3 = DualBranchAudioResNet(in_channels=2, base_channels=16)
    assert m3(x2).shape == (2, 2)

    assert isinstance(build_audio_model("dw_res_cnn", in_channels=1), DepthwiseResidualAudioCNN)

    adapter = AudioCNNDetectorAdapter(
        m3,
        name="test_dual",
        threshold=0.5,
        temperature=1.8,
        calibration_status="temperature_scaled",
        feature_config={"feature_type": "dual_mel_linear", "n_mels": 64, "max_frames": 192},
        chunk_config={"enabled": True, "chunk_sec": 2.0, "hop_sec": 1.0, "max_chunks": 3},
    )
    out = adapter.predict(_sine_wav(440.0, dur_sec=3.5), 16000)
    assert out.status == "completed"
    assert out.assessment in ("manipulation_indicated", "no_signal_detected")
    assert out.calibrated_probability is not None
    assert out.calibration_status == "temperature_scaled"
    assert out.metadata["chunks"] >= 2

    empty = adapter.predict(np.zeros((0,), dtype=np.float32), 16000)
    assert empty.status == "inconclusive"


def test_robustness_transforms_and_ffmpeg_reencode():
    wav = _sine_wav(440.0, dur_sec=1.0)
    noisy = add_gaussian_noise(wav, 10.0, np.random.default_rng(1))
    assert noisy.shape == wav.shape
    assert float(np.std(noisy - wav)) > 0.01

    padded = apply_gain_and_silence_pad(wav, gain_db=-6.0, pad_lead_sec=0.25, pad_trail_sec=0.25)
    assert padded.size == wav.size + 8000
    assert float(np.max(np.abs(padded[:3000]))) == 0.0

    mp3 = reencode_waveform_ffmpeg(wav, 16000, codec="libmp3lame", bitrate="64k")
    assert mp3.size > 10000
    assert np.isfinite(mp3).all()


def test_split_leakage_rejected():
    bad = [
        {"id": "a1", "split": "train", "sha256": "a" * 64, "groups": ["spk:s1", "orig:1"]},
        {"id": "a2", "split": "test", "sha256": "b" * 64, "groups": ["spk:s1", "orig:2"]},
    ]
    with pytest.raises(ValueError, match="Split leakage"):
        verify_audio_splits_disjoint(bad)

    bad_hash = [
        {"id": "a1", "split": "train", "sha256": "c" * 64, "groups": ["spk:s1"]},
        {"id": "a2", "split": "dev", "sha256": "c" * 64, "groups": ["spk:s2"]},
    ]
    with pytest.raises(ValueError, match="Split leakage"):
        verify_audio_splits_disjoint(bad_hash)


def test_train_pipeline_resume_and_reload_software_fixture(tmp_path: Path):
    """Software-only plumbing test using temporary synthetic tones (NOT a real benchmark)."""
    items = []
    splits = [("train", 16), ("dev", 8), ("calibration", 10), ("test", 8)]
    idx = 0
    for sp, count in splits:
        for i in range(count):
            cls = "bona_fide" if i % 2 == 0 else "spoof"
            freq = 250.0 + idx * 5 if cls == "bona_fide" else 1600.0 + idx * 5
            p = tmp_path / f"{sp}_{i}.wav"
            _write_wav(p, _sine_wav(freq, dur_sec=0.8))
            items.append(
                {
                    "id": f"aud_{idx:03d}",
                    "path": str(p),
                    "label": cls,
                    "split": sp,
                    "groups": [f"spk:{sp}_{i}", f"orig:{idx}"],
                    "sha256": sha256_file(p),
                    "source": "software_test_fixture",
                    "rights": "synthetic_unit_test_only",
                }
            )
            idx += 1
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")

    cfg = {
        "name": "unit_test_dw_res",
        "arch": "dw_res_cnn",
        "model_kwargs": {"num_classes": 2, "in_channels": 2, "base_channels": 8, "dropout": 0.1},
        "feature_config": {"feature_type": "dual_mel_linear", "n_mels": 40, "max_frames": 64},
        "chunk_config": {"enabled": False},
        "batch_size": 8,
        "lr": 0.005,
        "max_epochs": 2,
        "early_stop_patience": 3,
        "spec_aug_prob": 0.0,
    }
    out_dir = tmp_path / "run"
    res = train_candidate(
        cfg,
        items_path,
        out_dir,
        seed=17,
        device="cpu",
        use_lock=False,
        cache_dir=tmp_path / "cache",
    )
    assert res["calibration_status"] == "temperature_scaled"
    assert (out_dir / "audio-17.jsonl").is_file()
    pred_rows = [json.loads(line) for line in (out_dir / "audio-17.jsonl").read_text().splitlines() if line.strip()]
    assert len(pred_rows) == 8
    assert all(r["prediction"] in ("bona_fide", "spoof") and r["seed"] == 17 for r in pred_rows)

    adapter = load_audio_checkpoint(Path(res["checkpoint"]), device="cpu")
    out = adapter.predict(_sine_wav(1600.0, dur_sec=0.8), 16000)
    assert out.status == "completed"
    assert out.calibration_status == "temperature_scaled"

    # Resume from last.pt for epoch 3 (max_epochs capped internally to 12)
    res2 = train_candidate(
        cfg,
        items_path,
        out_dir,
        seed=17,
        device="cpu",
        resume=True,
        max_epochs_override=3,
        use_lock=False,
        cache_dir=tmp_path / "cache",
    )
    assert len(res2["history"]) == 3
