"""Audio anti-spoofing models, standardized 16 kHz feature extraction, chunk aggregation, and robustness helpers.

Preserves backward compatibility with legacy ``SpectrogramCNN`` / ``AudioCNNDetectorAdapter``
checkpoints while adding a compact depthwise-separable residual CNN with SE attention and
mean+std statistics pooling, dual-branch mel+linear spectral modeling, utterance-level chunk
aggregation, temperature-scaled calibration, and acoustic perturbation helpers.

Known limitations:
- Targets human (bona_fide) vs. synthesized/converted (spoof) speech only.
- Authentic dubbing, singing, background music, heavy codec clipping, and very short/silent
  clips can degrade reliability and should be treated cautiously.
- Performance on unseen languages or unseen neural vocoders may drop below in-domain scores.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import dct
from scipy.signal import resample_poly

from veritas.contracts import DetectorOutput

STANDARD_SAMPLE_RATE = 16000

AUDIO_MODEL_LIMITATIONS: tuple[str, ...] = (
    "Targets human (bona_fide) vs. synthesized/converted (spoof) speech; not calibrated for singing or music.",
    "Authentic dubbing, voice-over, or codec latency does not imply synthetic speech.",
    "Heavy background noise, extreme clipping, or aggressive lossy re-encoding can shift spoofing scores.",
    "Unseen languages, accents, or post-cutoff TTS/VC generators require separate external validation.",
)


def to_mono_float32(waveform: np.ndarray) -> np.ndarray:
    """Convert waveform array to contiguous 1-D float32 mono signal."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if wav.ndim == 2:
        # Handle both (samples, channels) and (channels, samples)
        if wav.shape[0] <= 8 and wav.shape[1] > wav.shape[0]:
            wav = wav.mean(axis=0)
        else:
            wav = wav.mean(axis=-1)
    elif wav.ndim > 2:
        wav = wav.reshape(-1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(wav, dtype=np.float32)


def resample_waveform(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = STANDARD_SAMPLE_RATE,
) -> np.ndarray:
    """Deterministic polyphase resampling to ``target_sr`` Hz."""
    wav = to_mono_float32(waveform)
    if wav.size == 0 or orig_sr == target_sr or orig_sr <= 0:
        return wav
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    out = resample_poly(wav, up, down).astype(np.float32)
    return np.ascontiguousarray(out)


def standardize_audio(
    waveform: np.ndarray,
    sample_rate_hz: int,
    *,
    target_sr: int = STANDARD_SAMPLE_RATE,
    peak_normalize: bool = False,
) -> np.ndarray:
    """Convert to mono float32 at 16 kHz with optional safe peak normalization."""
    wav = resample_waveform(waveform, orig_sr=sample_rate_hz, target_sr=target_sr)
    if peak_normalize and wav.size > 0:
        peak = float(np.max(np.abs(wav)))
        if peak > 1e-6:
            wav = wav / peak * 0.95
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def slice_audio_chunks(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    *,
    chunk_sec: float = 3.0,
    hop_sec: float = 1.5,
    max_chunks: int = 8,
    pad_short: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Deterministically slice an utterance into fixed-length chunks and return RMS energy weights."""
    wav = to_mono_float32(waveform)
    chunk_len = max(512, int(round(chunk_sec * sample_rate_hz)))
    hop_len = max(256, int(round(hop_sec * sample_rate_hz)))
    if wav.size == 0:
        return [np.zeros((chunk_len,), dtype=np.float32)], np.array([1.0], dtype=np.float32)
    if wav.size <= chunk_len:
        if pad_short:
            # Repeat-pad short speech gently rather than zero-padding away spectral texture
            reps = (chunk_len + wav.size - 1) // wav.size
            padded = np.tile(wav, reps)[:chunk_len].astype(np.float32)
            rms = float(np.sqrt(np.mean(padded ** 2))) + 1e-6
            return [padded], np.array([rms], dtype=np.float32)
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-6
        return [wav], np.array([rms], dtype=np.float32)

    starts = list(range(0, wav.size - chunk_len + 1, hop_len))
    if starts[-1] != wav.size - chunk_len:
        starts.append(wav.size - chunk_len)
    if len(starts) > max_chunks:
        pick = np.linspace(0, len(starts) - 1, max_chunks).round().astype(int)
        starts = [starts[i] for i in pick]

    chunks: list[np.ndarray] = []
    weights: list[float] = []
    for s in starts:
        c = wav[s : s + chunk_len].astype(np.float32)
        chunks.append(c)
        weights.append(float(np.sqrt(np.mean(c ** 2))) + 1e-6)
    return chunks, np.asarray(weights, dtype=np.float32)


@lru_cache(maxsize=16)
def _build_mel_filterbank(
    sample_rate_hz: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Cached triangular mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    hi = float(sample_rate_hz) / 2.0 if f_max is None else min(float(f_max), float(sample_rate_hz) / 2.0)
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + hi / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate_hz).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1) if right > left + 1 else center
        if center > left:
            hi_c = min(center, n_freqs)
            fb[m - 1, left:hi_c] = (np.arange(left, hi_c) - left) / float(center - left)
        if right > center:
            hi_r = min(right, n_freqs)
            fb[m - 1, center:hi_r] = (right - np.arange(center, hi_r)) / float(right - center)
    return fb


@lru_cache(maxsize=16)
def _build_linear_filterbank(
    sample_rate_hz: int,
    n_fft: int,
    n_filters: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Cached triangular linear-frequency filterbank matrix of shape (n_filters, n_fft // 2 + 1)."""
    hi = float(sample_rate_hz) / 2.0 if f_max is None else min(float(f_max), float(sample_rate_hz) / 2.0)
    hz_pts = np.linspace(f_min, hi, n_filters + 2)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate_hz).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_filters, n_freqs), dtype=np.float32)
    for m in range(1, n_filters + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1) if right > left + 1 else center
        if center > left:
            hi_c = min(center, n_freqs)
            fb[m - 1, left:hi_c] = (np.arange(left, hi_c) - left) / float(center - left)
        if right > center:
            hi_r = min(right, n_freqs)
            fb[m - 1, center:hi_r] = (right - np.arange(center, hi_r)) / float(right - center)
    return fb


def _power_spectrogram(
    waveform: np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
    pre_emphasis: float = 0.0,
) -> np.ndarray:
    """ComputeHann-windowed STFT power spectrogram of shape (T, F)."""
    wav = to_mono_float32(waveform)
    if pre_emphasis > 0.0 and wav.size > 1:
        wav = np.concatenate(([wav[0]], wav[1:] - pre_emphasis * wav[:-1])).astype(np.float32)
    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    window = np.hanning(n_fft).astype(np.float32)
    num_frames = 1 + (wav.size - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(num_frames, n_fft),
        strides=(wav.strides[0] * hop_length, wav.strides[0]),
    ).copy()
    return (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).astype(np.float32)


def _fit_frames(spec: np.ndarray, max_frames: int) -> np.ndarray:
    """Pad or deterministically subsample time axis (F, T) to ``max_frames``."""
    if spec.shape[1] < max_frames:
        return np.pad(spec, ((0, 0), (0, max_frames - spec.shape[1])))
    if spec.shape[1] == max_frames:
        return spec
    idx = np.linspace(0, spec.shape[1] - 1, max_frames).astype(int)
    return spec[:, idx]


def _zscore_per_channel(spec: np.ndarray) -> np.ndarray:
    std = float(spec.std())
    if std > 1e-6:
        return (spec - float(spec.mean())) / std
    return spec - float(spec.mean())


def compute_delta(spec: np.ndarray) -> np.ndarray:
    """Compute symmetric first-order temporal derivative along last axis of (F, T)."""
    if spec.shape[1] < 2:
        return np.zeros_like(spec, dtype=np.float32)
    padded = np.pad(spec, ((0, 0), (1, 1)), mode="edge")
    return (0.5 * (padded[:, 2:] - padded[:, :-2])).astype(np.float32)


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 40,
    max_frames: int = 128,
) -> np.ndarray:
    """Compute a deterministic log-mel spectrogram using numpy/scipy without torchaudio dependency."""
    spec = _power_spectrogram(waveform, n_fft=n_fft, hop_length=hop_length)
    fb = _build_mel_filterbank(int(sample_rate_hz), int(n_fft), int(n_mels))
    mel = np.log1p(spec @ fb.T).T  # (n_mels, T)
    mel = _fit_frames(mel, max_frames)
    mel = _zscore_per_channel(mel)
    return mel[None, ...].astype(np.float32)  # (1, n_mels, max_frames)


def compute_linear_log_power_spectrogram(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    n_fft: int = 512,
    hop_length: int = 160,
    n_bins: int = 64,
    max_frames: int = 128,
    pre_emphasis: float = 0.97,
) -> np.ndarray:
    """Compute binned linear-frequency log-power spectrogram preserving high-frequency artifacts."""
    del sample_rate_hz  # Nyquist determined by n_fft bins at standardized sr
    spec = _power_spectrogram(waveform, n_fft=n_fft, hop_length=hop_length, pre_emphasis=pre_emphasis)
    lps = np.log1p(spec).T  # (n_freqs, T)
    # Deterministically average/resample frequency axis to n_bins
    n_freqs = lps.shape[0]
    if n_freqs != n_bins:
        edges = np.linspace(0, n_freqs, n_bins + 1).round().astype(int)
        binned = np.empty((n_bins, lps.shape[1]), dtype=np.float32)
        for i in range(n_bins):
            lo, hi = edges[i], max(edges[i] + 1, edges[i + 1])
            binned[i] = lps[lo:hi].mean(axis=0)
        lps = binned
    lps = _fit_frames(lps, max_frames)
    lps = _zscore_per_channel(lps)
    return lps[None, ...].astype(np.float32)


def compute_lfcc(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    n_fft: int = 512,
    hop_length: int = 160,
    n_lfcc: int = 64,
    max_frames: int = 128,
    pre_emphasis: float = 0.97,
) -> np.ndarray:
    """Compute Linear Frequency Cepstral Coefficients (LFCC) for high-frequency vocoder artifacts."""
    spec = _power_spectrogram(waveform, n_fft=n_fft, hop_length=hop_length, pre_emphasis=pre_emphasis)
    fb = _build_linear_filterbank(int(sample_rate_hz), int(n_fft), int(n_lfcc))
    log_e = np.log1p(spec @ fb.T).T  # (n_lfcc, T)
    cep = dct(log_e, type=2, axis=0, norm="ortho").astype(np.float32)
    cep = _fit_frames(cep, max_frames)
    cep = _zscore_per_channel(cep)
    return cep[None, ...].astype(np.float32)


def extract_audio_features(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    *,
    feature_type: str = "log_mel",
    n_mels: int = 40,
    max_frames: int = 128,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Unified feature extractor returning (C, F, T) float32 tensor.

    Supported ``feature_type`` values:
    - ``"log_mel"``: (1, n_mels, max_frames)
    - ``"log_mel_delta"``: (2, n_mels, max_frames)
    - ``"dual_mel_linear"``: (2, n_mels, max_frames) [log-mel, linear log-power]
    - ``"mel_delta_linear"``: (3, n_mels, max_frames) [log-mel, delta, linear log-power]
    - ``"lfcc"``: (1, n_mels, max_frames)
    - ``"lfcc_delta_ddelta"``: (3, n_mels, max_frames) [lfcc, delta, delta-delta]
    - ``"mel_lfcc_linear"``: (3, n_mels, max_frames) [log-mel, lfcc, linear log-power]
    - ``"mel_lfcc_delta_linear"``: (4, n_mels, max_frames) [log-mel, lfcc, delta_lfcc, linear log-power]
    """
    if feature_type in ("lfcc", "lfcc_delta_ddelta"):
        lfcc = compute_lfcc(
            waveform,
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            n_lfcc=n_mels,
            max_frames=max_frames,
        )
        if feature_type == "lfcc":
            return lfcc
        d1 = _zscore_per_channel(compute_delta(lfcc[0]))[None, ...]
        d2 = _zscore_per_channel(compute_delta(d1[0]))[None, ...]
        return np.concatenate([lfcc, d1, d2], axis=0).astype(np.float32)

    mel = compute_log_mel_spectrogram(
        waveform,
        sample_rate_hz=sample_rate_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        max_frames=max_frames,
    )
    if feature_type == "log_mel":
        return mel
    if feature_type == "log_mel_delta":
        delta = _zscore_per_channel(compute_delta(mel[0]))[None, ...]
        return np.concatenate([mel, delta], axis=0).astype(np.float32)
    lps = compute_linear_log_power_spectrogram(
        waveform,
        sample_rate_hz=sample_rate_hz,
        n_fft=n_fft,
        hop_length=hop_length,
        n_bins=n_mels,
        max_frames=max_frames,
    )
    if feature_type == "dual_mel_linear":
        return np.concatenate([mel, lps], axis=0).astype(np.float32)
    if feature_type == "mel_delta_linear":
        delta = _zscore_per_channel(compute_delta(mel[0]))[None, ...]
        return np.concatenate([mel, delta, lps], axis=0).astype(np.float32)
    if feature_type in ("mel_lfcc_linear", "mel_lfcc_delta_linear"):
        lfcc = compute_lfcc(
            waveform,
            sample_rate_hz=sample_rate_hz,
            n_fft=n_fft,
            hop_length=hop_length,
            n_lfcc=n_mels,
            max_frames=max_frames,
        )
        if feature_type == "mel_lfcc_linear":
            return np.concatenate([mel, lfcc, lps], axis=0).astype(np.float32)
        d_lfcc = _zscore_per_channel(compute_delta(lfcc[0]))[None, ...]
        return np.concatenate([mel, lfcc, d_lfcc, lps], axis=0).astype(np.float32)
    raise ValueError(f"Unsupported feature_type: {feature_type!r}")


def spec_augment(
    feat: np.ndarray,
    *,
    freq_mask_param: int = 8,
    time_mask_param: int = 16,
    num_masks: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SpecAugment frequency and time masking (training augmentation only)."""
    g = rng or np.random.default_rng()
    out = feat.copy()
    _, n_freq, n_time = out.shape
    for _ in range(num_masks):
        if freq_mask_param > 0 and n_freq > 1:
            f = int(g.integers(0, min(freq_mask_param, n_freq) + 1))
            if f > 0:
                f0 = int(g.integers(0, max(1, n_freq - f + 1)))
                out[:, f0 : f0 + f, :] = 0.0
        if time_mask_param > 0 and n_time > 1:
            t = int(g.integers(0, min(time_mask_param, n_time) + 1))
            if t > 0:
                t0 = int(g.integers(0, max(1, n_time - t + 1)))
                out[:, :, t0 : t0 + t] = 0.0
    return out


def add_gaussian_noise(
    waveform: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add additive white Gaussian noise calibrated to target SNR in dB."""
    wav = to_mono_float32(waveform)
    if wav.size == 0:
        return wav
    sig_power = float(np.mean(wav ** 2))
    if sig_power < 1e-10:
        return wav.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    g = rng or np.random.default_rng(0)
    noise = g.normal(0.0, math.sqrt(noise_power), size=wav.shape).astype(np.float32)
    return np.clip(wav + noise, -1.0, 1.0).astype(np.float32)


def apply_gain_and_silence_pad(
    waveform: np.ndarray,
    *,
    gain_db: float = 0.0,
    pad_lead_sec: float = 0.0,
    pad_trail_sec: float = 0.0,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
) -> np.ndarray:
    """Apply gain scaling and optional leading/trailing silence padding."""
    wav = to_mono_float32(waveform)
    if gain_db != 0.0:
        wav = wav * float(10.0 ** (gain_db / 20.0))
    wav = np.clip(wav, -1.0, 1.0).astype(np.float32)
    lead = np.zeros((max(0, int(round(pad_lead_sec * sample_rate_hz))),), dtype=np.float32)
    trail = np.zeros((max(0, int(round(pad_trail_sec * sample_rate_hz))),), dtype=np.float32)
    if lead.size or trail.size:
        wav = np.concatenate([lead, wav, trail])
    return wav


def apply_waveform_augment(
    waveform: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply label-preserving acoustic gain/noise/shift augmentation for training."""
    g = rng or np.random.default_rng()
    wav = to_mono_float32(waveform).copy()
    if wav.size < 16:
        return wav
    # 1. Random gain (-3 to +3 dB)
    if float(g.random()) < 0.6:
        gain_db = float(g.uniform(-3.0, 3.0))
        wav = np.clip(wav * float(10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)
    # 2. Mild additive Gaussian noise (26-40 dB SNR)
    if float(g.random()) < 0.4:
        snr_db = float(g.uniform(26.0, 40.0))
        wav = add_gaussian_noise(wav, snr_db=snr_db, rng=g)
    # 3. Random circular shift (up to 0.2s)
    if float(g.random()) < 0.5 and wav.size > 3200:
        shift = int(g.integers(-3200, 3201))
        wav = np.roll(wav, shift)
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def reencode_waveform_ffmpeg(
    waveform: np.ndarray,
    sample_rate_hz: int = STANDARD_SAMPLE_RATE,
    *,
    codec: str = "libmp3lame",
    bitrate: str = "64k",
    timeout_sec: int = 20,
) -> np.ndarray:
    """Lossy round-trip re-encode via local ffmpeg (for robustness testing only)."""
    ext_map = {"libmp3lame": ".mp3", "aac": ".m4a", "libopus": ".ogg"}
    ext = ext_map.get(codec, ".mp3")
    wav = to_mono_float32(waveform)
    with tempfile.NamedTemporaryFile(suffix=ext, delete=True) as tmp_enc:
        cmd_enc = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "f32le", "-ar", str(sample_rate_hz), "-ac", "1", "-i", "pipe:0",
            "-c:a", codec, "-b:a", bitrate, tmp_enc.name,
        ]
        p_enc = subprocess.run(cmd_enc, input=wav.tobytes(), capture_output=True, timeout=timeout_sec, check=False)
        if p_enc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode ({codec}) failed: {p_enc.stderr.decode('utf-8', 'replace')[:200]}")
        cmd_dec = [
            "ffmpeg", "-v", "error",
            "-i", tmp_enc.name,
            "-vn", "-ac", "1", "-ar", str(sample_rate_hz), "-f", "f32le", "pipe:1",
        ]
        p_dec = subprocess.run(cmd_dec, capture_output=True, timeout=timeout_sec, check=False)
        if p_dec.returncode != 0 or not p_dec.stdout:
            raise RuntimeError(f"ffmpeg decode ({codec}) failed: {p_dec.stderr.decode('utf-8', 'replace')[:200]}")
    return np.frombuffer(p_dec.stdout, dtype=np.float32).copy()


def aggregate_chunk_logits(
    chunk_logits: np.ndarray | torch.Tensor,
    strategy: str = "mean",
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Aggregate (K, C) chunk logits into a single (C,) utterance logit vector."""
    arr = chunk_logits.detach().cpu().numpy() if isinstance(chunk_logits, torch.Tensor) else np.asarray(chunk_logits)
    if arr.ndim == 1:
        return arr.astype(np.float32)
    if arr.shape[0] == 1:
        return arr[0].astype(np.float32)
    if strategy == "mean":
        return arr.mean(axis=0).astype(np.float32)
    if strategy == "energy_weighted" and weights is not None and len(weights) == arr.shape[0]:
        w = np.asarray(weights, dtype=np.float32)
        denom = float(w.sum())
        if denom > 1e-8:
            return ((arr * w[:, None]).sum(axis=0) / denom).astype(np.float32)
        return arr.mean(axis=0).astype(np.float32)
    if strategy == "log_odds_mean":
        # Stable log-odds average (equivalent to geometric mean of probabilities)
        shifted = arr - arr.max(axis=1, keepdims=True)
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return log_p.mean(axis=0).astype(np.float32)
    if strategy == "max_spoof":
        idx = int(np.argmax(arr[:, 1] - arr[:, 0]))
        return arr[idx].astype(np.float32)
    return arr.mean(axis=0).astype(np.float32)


class SpectrogramCNN(nn.Module):
    """Original lightweight log-mel spectrogram CNN for audio anti-spoofing."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.2, in_channels: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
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


class _SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class _DWResBlock(nn.Module):
    """Depthwise-separable residual block with optional Squeeze-and-Excitation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_se: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.se = _SEBlock(out_ch) if use_se else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        h = self.se(self.drop(h))
        return self.act(h + self.skip(x))


def _stats_pool_2d(feat: torch.Tensor) -> torch.Tensor:
    """Global mean + std statistics pooling over (H, W) -> (B, 2*C)."""
    flat = feat.flatten(2)  # (B, C, H*W)
    mean = flat.mean(dim=-1)
    std = flat.var(dim=-1, unbiased=False).add(1e-6).sqrt()
    return torch.cat([mean, std], dim=-1)


class DepthwiseResidualAudioCNN(nn.Module):
    """Compact depthwise-separable residual CNN with SE attention and mean+std stats pooling."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 1,
        base_channels: int = 24,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            _DWResBlock(c1, c1, stride=1, use_se=True),
            _DWResBlock(c1, c2, stride=2, use_se=True, dropout=0.05),
        )
        self.stage2 = nn.Sequential(
            _DWResBlock(c2, c2, stride=1, use_se=True),
            _DWResBlock(c2, c3, stride=2, use_se=True, dropout=0.1),
        )
        self.stage3 = _DWResBlock(c3, c3, stride=2, use_se=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.LayerNorm(c3 * 2),
            nn.Dropout(dropout),
            nn.Linear(c3 * 2, c2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.head(_stats_pool_2d(h))


class DualBranchAudioResNet(nn.Module):
    """Dual-branch compact CNN combining log-mel (+ optional delta) and linear log-power branches."""

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 2,
        base_channels: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if in_channels < 2:
            raise ValueError("DualBranchAudioResNet requires in_channels >= 2 (mel + linear).")
        mel_in = in_channels - 1
        c1, c2 = base_channels, base_channels * 2
        self.mel_branch = nn.Sequential(
            nn.Conv2d(mel_in, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            _DWResBlock(c1, c2, stride=2, use_se=True, dropout=0.05),
            _DWResBlock(c2, c2, stride=2, use_se=True, dropout=0.1),
        )
        self.lin_branch = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            _DWResBlock(c1, c2, stride=2, use_se=True, dropout=0.05),
            _DWResBlock(c2, c2, stride=2, use_se=True, dropout=0.1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(c2 * 4),
            nn.Dropout(dropout),
            nn.Linear(c2 * 4, c2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mel_x = x[:, :-1, :, :]
        lin_x = x[:, -1:, :, :]
        m = _stats_pool_2d(self.mel_branch(mel_x))
        l = _stats_pool_2d(self.lin_branch(lin_x))
        return self.head(torch.cat([m, l], dim=-1))


def build_audio_model(
    arch: str = "spectrogram_cnn",
    *,
    num_classes: int = 2,
    in_channels: int = 1,
    base_channels: int = 24,
    dropout: float = 0.2,
) -> nn.Module:
    """Factory for compact custom audio anti-spoofing architectures."""
    key = arch.lower().strip()
    if key == "spectrogram_cnn":
        return SpectrogramCNN(num_classes=num_classes, dropout=dropout, in_channels=in_channels)
    if key == "dw_res_cnn":
        return DepthwiseResidualAudioCNN(
            num_classes=num_classes,
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
        )
    if key == "dual_spec_cnn":
        return DualBranchAudioResNet(
            num_classes=num_classes,
            in_channels=in_channels,
            base_channels=base_channels,
            dropout=dropout,
        )
    raise ValueError(f"Unknown audio model arch: {arch!r}")


class AudioCNNDetectorAdapter:
    """Offline AudioDetector adapter supporting single- or multi-chunk inference and temperature scaling."""

    def __init__(
        self,
        model: nn.Module,
        *,
        name: str = "veritas_spectrogram_cnn",
        revision: str = "0.1.0",
        threshold: float = 0.5,
        temperature: float = 1.0,
        calibration_status: str = "uncalibrated",
        feature_config: dict[str, Any] | None = None,
        chunk_config: dict[str, Any] | None = None,
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.name = name
        self.revision = revision
        self.threshold = float(threshold)
        self.temperature = float(max(0.05, temperature))
        self.calibration_status = calibration_status
        self.feature_config = dict(feature_config or {})
        self.chunk_config = dict(chunk_config or {})
        self.is_fixture_model = is_fixture_model
        self.device = device

    @torch.no_grad()
    def predict_logits(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int,
    ) -> tuple[np.ndarray, int]:
        """Standardize audio, extract chunk features, and return aggregated (2,) raw logits and chunk count."""
        wav = standardize_audio(waveform, sample_rate_hz, target_sr=STANDARD_SAMPLE_RATE)
        if wav.size == 0:
            return np.zeros((2,), dtype=np.float32), 0

        fcfg = self.feature_config
        feat_type = str(fcfg.get("feature_type", "log_mel"))
        n_mels = int(fcfg.get("n_mels", 40))
        max_frames = int(fcfg.get("max_frames", 128))
        n_fft = int(fcfg.get("n_fft", 512))
        hop_length = int(fcfg.get("hop_length", 160))

        ccfg = self.chunk_config
        if ccfg.get("enabled", False):
            chunks, weights = slice_audio_chunks(
                wav,
                sample_rate_hz=STANDARD_SAMPLE_RATE,
                chunk_sec=float(ccfg.get("chunk_sec", 3.0)),
                hop_sec=float(ccfg.get("hop_sec", 1.5)),
                max_chunks=int(ccfg.get("max_chunks", 8)),
            )
            agg_strategy = str(ccfg.get("aggregation", "energy_weighted"))
        else:
            chunks = [wav]
            weights = np.array([1.0], dtype=np.float32)
            agg_strategy = "mean"

        feats = np.stack(
            [
                extract_audio_features(
                    c,
                    STANDARD_SAMPLE_RATE,
                    feature_type=feat_type,
                    n_mels=n_mels,
                    max_frames=max_frames,
                    n_fft=n_fft,
                    hop_length=hop_length,
                )
                for c in chunks
            ],
            axis=0,
        )
        x = torch.from_numpy(feats).to(self.device)
        logits = self.model(x).detach().cpu().numpy()
        agg = aggregate_chunk_logits(logits, strategy=agg_strategy, weights=weights)
        return agg, len(chunks)

    @torch.no_grad()
    def predict(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int,
        metadata: dict[str, Any] | None = None,
    ) -> DetectorOutput:
        del metadata
        if waveform.size == 0:
            return DetectorOutput(
                assessment="inconclusive",
                status="inconclusive",
                provider=self.name,
                model_revision=self.revision,
                detail="Empty waveform supplied.",
            )
        logits, n_chunks = self.predict_logits(waveform, sample_rate_hz=sample_rate_hz)
        if n_chunks == 0:
            return DetectorOutput(
                assessment="inconclusive",
                status="inconclusive",
                provider=self.name,
                model_revision=self.revision,
                detail="Empty waveform after standardization.",
            )
        # Raw uncalibrated probability (temperature = 1.0)
        shifted = logits - logits.max()
        ex = np.exp(shifted)
        raw_prob = float(ex[1] / ex.sum())

        cal_prob: float | None = None
        if self.calibration_status == "temperature_scaled":
            cal_logits = logits / self.temperature
            cshift = cal_logits - cal_logits.max()
            cex = np.exp(cshift)
            cal_prob = round(float(cex[1] / cex.sum()), 5)

        decision_score = cal_prob if cal_prob is not None else raw_prob
        assessment = "manipulation_indicated" if decision_score >= self.threshold else "no_signal_detected"
        warnings = ["fixture_trained_weights_not_for_real_forensics"] if self.is_fixture_model else []
        return DetectorOutput(
            assessment=assessment,
            status="completed",
            raw_score=round(raw_prob, 5),
            calibrated_probability=cal_prob,
            calibration_status=self.calibration_status,
            provider=self.name,
            model_revision=self.revision,
            detail=(
                f"Audio anti-spoofing CNN ({self.name}) evaluated at {STANDARD_SAMPLE_RATE} Hz "
                f"over {n_chunks} chunk(s) (independent of ASR)."
            ),
            warnings=warnings,
            metadata={
                "chunks": n_chunks,
                "threshold": self.threshold,
                "temperature": self.temperature,
                "limitations": list(AUDIO_MODEL_LIMITATIONS),
            },
        )


def load_audio_checkpoint(path: Path, *, device: str = "cpu") -> AudioCNNDetectorAdapter:
    """Load legacy SpectrogramCNN or rich multi-architecture audio checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    arch = str(ckpt.get("arch", "spectrogram_cnn"))
    mkw = dict(ckpt.get("model_kwargs") or {})
    model = build_audio_model(arch, **mkw)
    model.load_state_dict(ckpt["state_dict"])
    return AudioCNNDetectorAdapter(
        model,
        name=str(ckpt.get("name", f"veritas_{arch}")),
        revision=str(ckpt.get("revision", "0.1.0")),
        threshold=float(ckpt.get("threshold", 0.5)),
        temperature=float(ckpt.get("temperature", 1.0)),
        calibration_status=str(ckpt.get("calibration_status", "uncalibrated")),
        feature_config=dict(ckpt.get("feature_config") or {}),
        chunk_config=dict(ckpt.get("chunk_config") or {}),
        is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        device=device,
    )
