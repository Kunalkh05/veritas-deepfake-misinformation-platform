"""Audio anti-spoofing model: original compact log-mel spectrogram CNN and feature helper."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from veritas.contracts import DetectorOutput


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate_hz: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 40,
    max_frames: int = 128,
) -> np.ndarray:
    """Compute a deterministic log-mel spectrogram using numpy/scipy without torchaudio dependency."""
    wav = waveform.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    window = np.hanning(n_fft).astype(np.float32)
    num_frames = 1 + (wav.size - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(num_frames, n_fft),
        strides=(wav.strides[0] * hop_length, wav.strides[0]),
    ).copy()
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2  # (T, F)
    # Build triangular mel filterbank
    f_min, f_max = 20.0, float(sample_rate_hz) / 2.0
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate_hz).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    mel = np.log1p(spec @ fb.T)  # (T, n_mels)
    mel = mel.T  # (n_mels, T)
    if mel.shape[1] < max_frames:
        mel = np.pad(mel, ((0, 0), (0, max_frames - mel.shape[1])))
    else:
        idx = np.linspace(0, mel.shape[1] - 1, max_frames).astype(int)
        mel = mel[:, idx]
    std = float(mel.std())
    if std > 1e-6:
        mel = (mel - float(mel.mean())) / std
    return mel[None, ...].astype(np.float32)  # (1, n_mels, max_frames)


class SpectrogramCNN(nn.Module):
    """Original lightweight log-mel spectrogram CNN for audio anti-spoofing."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(mel).flatten(1))


class AudioCNNDetectorAdapter:
    def __init__(
        self,
        model: SpectrogramCNN,
        *,
        name: str = "veritas_spectrogram_cnn",
        revision: str = "0.1.0",
        threshold: float = 0.5,
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.name = name
        self.revision = revision
        self.threshold = threshold
        self.is_fixture_model = is_fixture_model
        self.device = device

    @torch.no_grad()
    def predict(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int,
        metadata: dict[str, Any] | None = None,
    ) -> DetectorOutput:
        if waveform.size == 0:
            return DetectorOutput(
                assessment="inconclusive",
                status="inconclusive",
                provider=self.name,
                model_revision=self.revision,
                detail="Empty waveform supplied.",
            )
        mel = compute_log_mel_spectrogram(waveform, sample_rate_hz=sample_rate_hz)
        x = torch.from_numpy(mel).unsqueeze(0).to(self.device)
        score = float(torch.softmax(self.model(x), dim=-1)[0, 1].cpu().item())
        assessment = "manipulation_indicated" if score >= self.threshold else "no_signal_detected"
        warnings = ["fixture_trained_weights_not_for_real_forensics"] if self.is_fixture_model else []
        return DetectorOutput(
            assessment=assessment,
            status="completed",
            raw_score=round(score, 5),
            calibrated_probability=None,
            calibration_status="uncalibrated",
            provider=self.name,
            model_revision=self.revision,
            detail=f"Log-mel spectrogram CNN evaluated at {sample_rate_hz} Hz (independent of ASR).",
            warnings=warnings,
        )
