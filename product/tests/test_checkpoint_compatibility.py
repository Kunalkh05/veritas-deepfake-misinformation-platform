"""PyTorch integration checks for serving real and legacy Veritas checkpoints."""
import numpy as np
import pytest
import torch

from veritas.engine import Engine
from veritas.models.audio_forensics import build_audio_model
from veritas.models.image_forensics import _CIFAKE_MANIFEST, build_image_model, load_image_detector
from veritas.models.video_forensics import build_temporal_head
from veritas.registry import AssetManifest


def manifest(task):
    return AssetManifest("test_detector", task, "veritas_local", "test", "1", "MIT")


@pytest.mark.parametrize("arch", ["depthwise", "multibranch"])
def test_image_fusion_and_calibration(tmp_path, arch):
    path = tmp_path / "image.pt"
    cfg = dict(arch=arch, use_fft=True, use_highpass=True, input_size=64, feat_dim=24)
    model = build_image_model(cfg)
    torch.save(dict(config=cfg, state_dict=model.state_dict(), temperature=0.8, threshold=0.445,
                    calibration_status="calibrated", manifest_sha256=_CIFAKE_MANIFEST), path)
    original = load_image_detector(path)
    fused = Engine._load_image_cnn(manifest("image_synthesis"), path)
    assert (fused.input_size, fused.threshold, fused.temperature) == (64, 0.445, 0.8)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.model.modules())
    for size in [32, 143]:
        x = np.random.default_rng(123).integers(0, 256, (size, size, 3), dtype=np.uint8)
        np.testing.assert_allclose(fused.predict_logits(x), original.predict_logits(x), atol=2e-5, rtol=1e-4)
        out = fused.predict(x)
        assert (out.calibrated_probability is not None) == (size == 32)
        assert bool(out.warnings) == (size != 32)


@pytest.mark.parametrize("legacy", [False, True])
def test_video_dispatch(tmp_path, legacy):
    path = tmp_path / "video.pt"
    cfg = {"arch": "pooling"} if legacy else {"arch": "tconv", "hidden_dim": 24, "dropout": 0.1}
    model = build_temporal_head(**cfg)
    key = "state_dict" if legacy else "model_state_dict"
    torch.save({key: model.state_dict(), "config": dict(cfg, missing_face_policy="abstain_no_face"),
                "temperature": 1.4, "calibration_status": "calibrated"}, path)
    adapter = Engine._load_video_head(manifest("video_forgery"), path)
    assert adapter.temperature == 1.4 and adapter.missing_face_policy == "abstain_no_face"
    assert type(adapter.model) is type(model)


def test_audio_dispatch(tmp_path):
    path = tmp_path / "audio.pt"
    model = build_audio_model("dw_res_cnn", base_channels=16)
    torch.save(dict(arch="dw_res_cnn", model_kwargs={"base_channels": 16}, state_dict=model.state_dict(),
                    chunk_config={"enabled": True}, feature_config={"n_mels": 48}, temperature=1.3), path)
    detector = Engine._load_audio_cnn(manifest("audio_spoof"), path)
    assert detector.temperature == 1.3 and detector.chunk_config["enabled"]
    assert detector.feature_config["n_mels"] == 48 and detector.name == "test_detector"
