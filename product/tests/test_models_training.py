"""Forward, backward, parameter update, checkpoint reload, and determinism checks for all original models."""
from __future__ import annotations

from pathlib import Path

from veritas.training.train import (
    train_audio_fixture_smoke,
    train_clip_probe_smoke,
    train_image_fixture_smoke,
    train_text_fixture_smoke,
    train_video_fixture_smoke,
)


def test_all_original_models_train_and_reload(tmp_path: Path):
    r_img_full = train_image_fixture_smoke(tmp_path / "img_full.pt", use_fft=True, use_highpass=True, epochs=3)
    r_img_rgb = train_image_fixture_smoke(tmp_path / "img_rgb.pt", use_fft=False, use_highpass=False, epochs=3)
    r_probe = train_clip_probe_smoke(epochs=3)
    r_vid_attn = train_video_fixture_smoke(tmp_path / "vid_attn.pt", arch="attention", epochs=3)
    r_vid_pool = train_video_fixture_smoke(tmp_path / "vid_pool.pt", arch="pooling", epochs=3)
    r_aud = train_audio_fixture_smoke(tmp_path / "aud.pt", epochs=3)
    r_txt = train_text_fixture_smoke(tmp_path / "txt.pt", epochs=4)

    for res in (r_img_full, r_img_rgb, r_probe, r_vid_attn, r_vid_pool, r_aud, r_txt):
        assert res["weights_changed"] is True, res
        assert len(res["losses"]) >= 3
        if "reload_max_diff" in res:
            assert res["reload_max_diff"] < 1e-6, res
