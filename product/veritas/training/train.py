"""Reproducible CPU training, parameter-update verification, checkpoint save/resume, and export."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from veritas.models.audio_forensics import SpectrogramCNN
from veritas.models.image_forensics import FrozenEncoderLinearHead, MultiBranchImageCNN
from veritas.models.text_verifier import EvidencePairClassifier, HashingMultilingualTokenizer
from veritas.models.video_forensics import TemporalAttentionHead, TemporalPoolingHead


def set_deterministic(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _param_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.named_parameters()):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def train_image_fixture_smoke(
    out_path: Path,
    *,
    use_fft: bool = True,
    use_highpass: bool = True,
    epochs: int = 4,
    seed: int = 42,
    n_samples: int = 24,
) -> dict[str, Any]:
    """Bounded procedural smoke train/reload check for MultiBranchImageCNN (plumbing ONLY)."""
    set_deterministic(seed)
    t0 = time.perf_counter()
    model = MultiBranchImageCNN(use_fft=use_fft, use_highpass=use_highpass)
    init_hash = _param_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    rng = np.random.default_rng(seed)
    # Procedural signal: class 1 adds high-frequency checkerboard energy
    rgbs, ffts, hps, labels = [], [], [], []
    for i in range(n_samples):
        y = i % 2
        base = rng.normal(0.0, 0.3, size=(3, 64, 64)).astype(np.float32)
        if y == 1:
            grid = np.indices((64, 64)).sum(axis=0) % 2
            base += (grid - 0.5) * 0.8
        rgbs.append(base)
        ffts.append(np.abs(np.fft.fftshift(np.fft.fft2(base[0]))).astype(np.float32)[None] * 0.05)
        hps.append(base * 0.5)
        labels.append(y)

    xr = torch.tensor(np.stack(rgbs))
    xf = torch.tensor(np.stack(ffts))
    xh = torch.tensor(np.stack(hps))
    yy = torch.tensor(labels, dtype=torch.long)

    losses = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(xr, xf, xh)
        loss = loss_fn(logits, yy)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))

    trained_hash = _param_hash(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"use_fft": use_fft, "use_highpass": use_highpass},
            "seed": seed,
            "is_fixture_model": True,
            "calibration_status": "uncalibrated",
        },
        out_path,
    )

    # Reload determinism check
    reloaded = MultiBranchImageCNN(use_fft=use_fft, use_highpass=use_highpass)
    ckpt = torch.load(out_path, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(ckpt["state_dict"])
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        diff = float((model(xr[:2], xf[:2], xh[:2]) - reloaded(xr[:2], xf[:2], xh[:2])).abs().max().item())

    return {
        "model": "MultiBranchImageCNN",
        "branches": {"rgb": True, "fft": use_fft, "highpass": use_highpass},
        "init_hash": init_hash,
        "trained_hash": trained_hash,
        "weights_changed": init_hash != trained_hash,
        "losses": losses,
        "reload_max_diff": diff,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        "scope": "procedural_fixture_plumbing_only",
    }


def train_clip_probe_smoke(seed: int = 42, epochs: int = 5) -> dict[str, Any]:
    set_deterministic(seed)
    model = FrozenEncoderLinearHead(embed_dim=64, num_classes=2)
    init_hash = _param_hash(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(20, 64)
    y = torch.tensor([i % 2 for i in range(20)], dtype=torch.long)
    x[y == 1] += 0.8
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))
    return {
        "model": "FrozenEncoderLinearHead",
        "weights_changed": init_hash != _param_hash(model),
        "losses": losses,
        "scope": "procedural_fixture_plumbing_only",
    }


def train_video_fixture_smoke(out_path: Path, *, arch: str = "attention", epochs: int = 4, seed: int = 42) -> dict[str, Any]:
    set_deterministic(seed)
    model: nn.Module = TemporalPoolingHead(embed_dim=64) if arch == "pooling" else TemporalAttentionHead(embed_dim=64)
    init_hash = _param_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    seq = torch.randn(16, 6, 64)
    mask = torch.ones(16, 6)
    mask[0, 4:] = 0.0
    y = torch.tensor([i % 2 for i in range(16)], dtype=torch.long)
    seq[y == 1, 1:3, :] += 1.2
    losses = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(seq, mask)
        logits = out[0] if isinstance(out, tuple) else out
        loss = nn.CrossEntropyLoss()(logits, y)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": {"arch": arch}, "is_fixture_model": True}, out_path)
    reloaded = TemporalPoolingHead(embed_dim=64) if arch == "pooling" else TemporalAttentionHead(embed_dim=64)
    reloaded.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True)["state_dict"])
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        a = model(seq[:2], mask[:2])
        b = reloaded(seq[:2], mask[:2])
        la = a[0] if isinstance(a, tuple) else a
        lb = b[0] if isinstance(b, tuple) else b
        diff = float((la - lb).abs().max().item())
    return {
        "model": f"VideoTemporal({arch})",
        "weights_changed": init_hash != _param_hash(model),
        "losses": losses,
        "reload_max_diff": diff,
        "scope": "procedural_fixture_plumbing_only",
    }


def train_audio_fixture_smoke(out_path: Path, *, epochs: int = 4, seed: int = 42) -> dict[str, Any]:
    set_deterministic(seed)
    model = SpectrogramCNN()
    init_hash = _param_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    x = torch.randn(16, 1, 40, 64)
    y = torch.tensor([i % 2 for i in range(16)], dtype=torch.long)
    x[y == 1, :, 20:, :] += 1.0
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "is_fixture_model": True}, out_path)
    reloaded = SpectrogramCNN()
    reloaded.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True)["state_dict"])
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        diff = float((model(x[:2]) - reloaded(x[:2])).abs().max().item())
    return {
        "model": "SpectrogramCNN",
        "weights_changed": init_hash != _param_hash(model),
        "losses": losses,
        "reload_max_diff": diff,
        "scope": "procedural_fixture_plumbing_only",
    }


def train_text_fixture_smoke(out_path: Path, *, epochs: int = 6, seed: int = 42) -> dict[str, Any]:
    set_deterministic(seed)
    tok = HashingMultilingualTokenizer()
    pairs = [
        ("Nagpur flooded in 2021", "Heavy rainfall caused waterlogging in Nagpur on 12 September 2021", 0),
        ("Pune metro opened in 2026", "Pune metro extension opened for passengers in December 2026", 0),
        ("Government announced 500 crore subsidy", "The government did not announce a 500 crore subsidy", 1),
        ("This clip was recorded in Nagpur today", "It is an old video from 2021, not recorded today", 1),
        ("पुणे मेट्रो सुरू झाली", "पुणे मेट्रोचा नवीन टप्पा 2026 मध्ये सुरू करण्यात आला", 0),
        ("Weather was sunny in London", "Solar subsidy allocation was debated in Maharashtra", 2),
        ("Cricket match ended in draw", "New bridge opened in Assam in 2025", 2),
        ("नागपुर में आज बाढ़ आई", "नागपुर में कोई बाढ़ नहीं आई थी", 1),
    ]
    c_ids = torch.tensor([tok.encode(p[0]) for p in pairs], dtype=torch.long)
    e_ids = torch.tensor([tok.encode(p[1]) for p in pairs], dtype=torch.long)
    y = torch.tensor([p[2] for p in pairs], dtype=torch.long)
    model = EvidencePairClassifier()
    init_hash = _param_hash(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(c_ids, e_ids), y)
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "is_fixture_model": True}, out_path)
    reloaded = EvidencePairClassifier()
    reloaded.load_state_dict(torch.load(out_path, map_location="cpu", weights_only=True)["state_dict"])
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        diff = float((model(c_ids[:2], e_ids[:2]) - reloaded(c_ids[:2], e_ids[:2])).abs().max().item())
    return {
        "model": "EvidencePairClassifier",
        "weights_changed": init_hash != _param_hash(model),
        "losses": losses,
        "reload_max_diff": diff,
        "scope": "procedural_fixture_plumbing_only",
    }


def run_all_training_smoke(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "image_rgb_fft_hp": train_image_fixture_smoke(out_dir / "fixture_image_full.pt", use_fft=True, use_highpass=True),
        "image_rgb_only": train_image_fixture_smoke(out_dir / "fixture_image_rgb.pt", use_fft=False, use_highpass=False),
        "image_rgb_fft": train_image_fixture_smoke(out_dir / "fixture_image_fft.pt", use_fft=True, use_highpass=False),
        "clip_linear_probe": train_clip_probe_smoke(),
        "video_attention": train_video_fixture_smoke(out_dir / "fixture_video_attn.pt", arch="attention"),
        "video_pooling": train_video_fixture_smoke(out_dir / "fixture_video_pool.pt", arch="pooling"),
        "audio_spectrogram_cnn": train_audio_fixture_smoke(out_dir / "fixture_audio_cnn.pt"),
        "text_evidence_pair_nn": train_text_fixture_smoke(out_dir / "fixture_text_pair.pt"),
    }
    (out_dir / "train_smoke.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res
