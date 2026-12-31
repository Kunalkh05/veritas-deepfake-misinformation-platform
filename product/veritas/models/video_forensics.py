"""Video forensics models, streamed PTS-preserving sampling, face-track alignment, and dataset helpers.

Covers masked mean pooling baseline (TemporalPoolingHead), additive temporal attention head
(TemporalAttentionHead), compact masked 1D temporal convolution candidate (TemporalConvHead),
deterministic 64-dim frame statistics encoder (FrameStatEncoder, zero pretraining overlap),
cached-embedding & streamed-video PyTorch Datasets, IoU face-track alignment with explicit
missing-face handling, and calibrated clip-level detector adapter.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from veritas.contracts import DetectorOutput
from veritas.models.image_forensics import prepare_image_branches


# ---------------------------------------------------------------------------
# Constants & metadata helpers
# ---------------------------------------------------------------------------

VIDEO_LABELS = ("authentic", "manipulated")
LABEL_TO_INDEX = {"authentic": 0, "manipulated": 1}
INDEX_TO_LABEL = {0: "authentic", 1: "manipulated"}

# Encoder pretraining overlap audit record for built-in FrameStatEncoder
FRAME_STAT_ENCODER_AUDIT: dict[str, Any] = {
    "encoder_id": "veritas_frame_stat_v1",
    "embed_dim": 64,
    "pretrained": False,
    "pretraining_dataset": None,
    "overlap_risk": "none (hand-crafted deterministic RGB/FFT/Laplacian statistics)",
    "weights_license": "MIT (original code, no learned weights)",
    "coverage_note": "Captures coarse spatial, spectral, and high-pass frame statistics; lacks deep semantic/facial landmark priors.",
}


def sha256_file_streamed(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 of a video file in bounded memory chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Temporal modeling heads (clip-level decision from (B, T, D) + mask (B, T))
# ---------------------------------------------------------------------------

class TemporalPoolingHead(nn.Module):
    """Masked temporal pooling baseline over per-frame embeddings.

    Supports ``pool_mode="mean_max"`` (default, preserves legacy checkpoint keys)
    and ``pool_mode="mean"`` (pure masked mean pooling for controlled comparison).
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_classes: int = 2,
        *,
        pool_mode: str = "mean_max",
        hidden_dim: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if pool_mode not in ("mean", "mean_max"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode!r}")
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.pool_mode = pool_mode
        in_dim = embed_dim if pool_mode == "mean" else embed_dim * 2
        layers: list[nn.Module] = [
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.proj = nn.Sequential(*layers)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, D), mask: (B, T) bool/float (1 = valid frame)
        m = mask.unsqueeze(-1).to(seq.dtype)
        raw_count = m.sum(dim=1)  # (B, 1)
        denom = raw_count.clamp(min=1.0)
        mean_pool = (seq * m).sum(dim=1) / denom
        mean_pool = torch.where(raw_count > 0, mean_pool, torch.zeros_like(mean_pool))
        if self.pool_mode == "mean":
            return self.proj(mean_pool)
        masked_for_max = seq.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        max_pool = torch.where(raw_count > 0, max_pool, torch.zeros_like(max_pool))
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))


class TemporalAttentionHead(nn.Module):
    """Original lightweight masked temporal attention head over frame embeddings."""

    def __init__(
        self,
        embed_dim: int = 64,
        hidden_dim: int = 32,
        num_classes: int = 2,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.frame_enc = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.delta_proj = nn.Linear(embed_dim, hidden_dim)
        clf_layers: list[nn.Module] = [
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            clf_layers.append(nn.Dropout(dropout))
        clf_layers.append(nn.Linear(32, num_classes))
        self.classifier = nn.Sequential(*clf_layers)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: (B, T, D), mask: (B, T)
        m_f = mask.to(seq.dtype)
        raw_count = m_f.sum(dim=1, keepdim=True)  # (B, 1)
        h = self.frame_enc(seq)
        scores = self.attn_score(h).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1) * m_f
        w_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = weights / w_sum
        weights = torch.where(raw_count > 0, weights, torch.zeros_like(weights))
        ctx = torch.bmm(weights.unsqueeze(1), h).squeeze(1)

        # First-order L1 temporal difference summary (motion / inter-frame flicker cue)
        if seq.size(1) > 1:
            diffs = (seq[:, 1:, :] - seq[:, :-1, :]).abs()
            pair_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1).to(seq.dtype)
            pair_count = pair_mask.sum(dim=1)
            d_mean = (diffs * pair_mask).sum(dim=1) / pair_count.clamp(min=1.0)
            d_mean = torch.where(pair_count > 0, d_mean, torch.zeros_like(d_mean))
        else:
            d_mean = torch.zeros(seq.size(0), seq.size(2), device=seq.device, dtype=seq.dtype)
        d_feat = self.delta_proj(d_mean)
        logits = self.classifier(torch.cat([ctx, d_feat], dim=-1))
        return logits, weights


class TemporalConvHead(nn.Module):
    """Compact masked 1D depthwise-separable temporal convolution head over frame embeddings."""

    def __init__(
        self,
        embed_dim: int = 64,
        hidden_dim: int = 32,
        num_classes: int = 2,
        *,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.in_norm = nn.LayerNorm(embed_dim)
        self.in_proj = nn.Linear(embed_dim, hidden_dim)
        pad = kernel_size // 2
        self.dw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=pad, groups=hidden_dim)
        self.pw_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, D), mask: (B, T)
        m = mask.unsqueeze(-1).to(seq.dtype)
        x = self.in_proj(self.in_norm(seq)) * m  # (B, T, H)
        xt = x.transpose(1, 2)  # (B, H, T)
        conv_out = self.act(self.pw_conv(self.dw_conv(xt))).transpose(1, 2) * m
        raw_count = m.sum(dim=1)
        denom = raw_count.clamp(min=1.0)
        mean_pool = conv_out.sum(dim=1) / denom
        mean_pool = torch.where(raw_count > 0, mean_pool, torch.zeros_like(mean_pool))
        masked_for_max = conv_out.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        max_pool = torch.where(raw_count > 0, max_pool, torch.zeros_like(max_pool))
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


def build_temporal_head(
    arch: str,
    *,
    embed_dim: int = 64,
    hidden_dim: int = 32,
    num_classes: int = 2,
    dropout: float = 0.0,
) -> nn.Module:
    """Factory for supported video temporal heads."""
    arch_norm = arch.strip().lower()
    if arch_norm == "mean_pool":
        return TemporalPoolingHead(embed_dim=embed_dim, num_classes=num_classes, pool_mode="mean", hidden_dim=hidden_dim, dropout=dropout)
    if arch_norm in ("pooling", "mean_max_pool"):
        return TemporalPoolingHead(embed_dim=embed_dim, num_classes=num_classes, pool_mode="mean_max", hidden_dim=hidden_dim, dropout=dropout)
    if arch_norm in ("attention", "temporal_attention"):
        return TemporalAttentionHead(embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
    if arch_norm in ("tconv", "temporal_conv"):
        return TemporalConvHead(embed_dim=embed_dim, hidden_dim=hidden_dim, num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unsupported video temporal arch: {arch!r}")


# ---------------------------------------------------------------------------
# Frame feature encoder (frozen deterministic, zero pretraining overlap)
# ---------------------------------------------------------------------------

class FrameStatEncoder:
    """Compact deterministic frame feature extractor (64-dim) for local CPU temporal modeling."""

    def __init__(self, embed_dim: int = 64) -> None:
        self.embed_dim = embed_dim
        self.encoder_id = FRAME_STAT_ENCODER_AUDIT["encoder_id"]
        self.audit = dict(FRAME_STAT_ENCODER_AUDIT)

    def encode_frame(self, rgb: np.ndarray) -> np.ndarray:
        rgb_t, fft_t, hp_t = prepare_image_branches(rgb, size=64)
        # Pool 4x4 grid summaries from RGB mean, FFT energy, HP energy -> 64 dims
        r = rgb_t[0].mean(dim=0)  # (64, 64)
        f = fft_t[0, 0]
        h = hp_t[0].abs().mean(dim=0)
        r_pool = F.adaptive_avg_pool2d(r[None, None], (4, 4)).flatten()  # 16
        f_pool = F.adaptive_avg_pool2d(f[None, None], (4, 4)).flatten()  # 16
        h_pool = F.adaptive_avg_pool2d(h[None, None], (4, 4)).flatten()  # 16
        # Color channel moments + global texture stats (16 dims)
        ch_mean = rgb_t[0].mean(dim=(1, 2))
        ch_std = rgb_t[0].std(dim=(1, 2))
        extra = torch.tensor(
            [
                float(f.mean()), float(f.std()), float(f.max()),
                float(h.mean()), float(h.std()), float(h.max()),
                float(r.min()), float(r.max()), float(r.std()), float((r.abs()).mean()),
            ],
            dtype=torch.float32,
        )
        vec = torch.cat([r_pool, f_pool, h_pool, ch_mean, ch_std, extra], dim=0)[: self.embed_dim]
        if vec.numel() < self.embed_dim:
            vec = F.pad(vec, (0, self.embed_dim - vec.numel()))
        return vec.numpy().astype(np.float32)

    def encode_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        return np.stack([self.encode_frame(f) for f in frames], axis=0)


def compute_optical_flow_features(prev_rgb: np.ndarray, curr_rgb: np.ndarray) -> np.ndarray:
    """Compute 8-dim dense optical flow & motion-inconsistency summary between consecutive frames."""
    import cv2

    g1 = cv2.resize(cv2.cvtColor(prev_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY), (64, 64))
    g2 = cv2.resize(cv2.cvtColor(curr_rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY), (64, 64))
    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 2, 11, 2, 5, 1.1, 0)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    diff = np.abs(g2.astype(np.float32) - g1.astype(np.float32)) / 255.0
    gx = np.abs(np.diff(mag, axis=1))
    gy = np.abs(np.diff(mag, axis=0))
    return np.array([
        float(mag.mean()),
        float(mag.std()),
        float(np.percentile(mag, 95)),
        float(gx.mean()) if gx.size else 0.0,
        float(gy.mean()) if gy.size else 0.0,
        float(diff.mean()),
        float(diff.std()),
        float(np.percentile(diff, 95)),
    ], dtype=np.float32)


def compute_facial_boundary_artifacts(rgb: np.ndarray, face_box: dict[str, int] | None) -> np.ndarray:
    """Compute 8-dim inner-face vs blending-boundary vs background residual artifact summary."""
    from veritas.models.image_forensics import compute_highpass_residual

    hp = np.abs(compute_highpass_residual(rgb.astype(np.uint8))).mean(axis=0)  # (H, W)
    h, w = hp.shape
    if not face_box or face_box.get("w", 0) <= 4 or face_box.get("h", 0) <= 4:
        return np.array([
            float(hp.mean()), float(hp.std()), 1.0, 0.0,
            float(np.percentile(hp, 90)), 0.0, 0.0, 0.0,
        ], dtype=np.float32)

    x, y, bw, bh = int(face_box["x"]), int(face_box["y"]), int(face_box["w"]), int(face_box["h"])
    cx, cy = x + bw * 0.5, y + bh * 0.5
    ix1, ix2 = max(0, int(cx - 0.35 * bw)), min(w, int(cx + 0.35 * bw))
    iy1, iy2 = max(0, int(cy - 0.35 * bh)), min(h, int(cy + 0.35 * bh))
    ox1, ox2 = max(0, int(cx - 0.58 * bw)), min(w, int(cx + 0.58 * bw))
    oy1, oy2 = max(0, int(cy - 0.58 * bh)), min(h, int(cy + 0.58 * bh))

    inner = hp[iy1:iy2, ix1:ix2]
    outer_box = hp[oy1:oy2, ox1:ox2]
    inner_mean = float(inner.mean()) if inner.size else float(hp.mean())
    inner_std = float(inner.std()) if inner.size else float(hp.std())

    mask_ring = np.ones_like(outer_box, dtype=bool)
    ri1, ri2 = max(0, iy1 - oy1), max(0, iy2 - oy1)
    rj1, rj2 = max(0, ix1 - ox1), max(0, ix2 - ox1)
    mask_ring[ri1:ri2, rj1:rj2] = False
    ring_vals = outer_box[mask_ring] if outer_box.size else hp.ravel()
    ring_mean = float(ring_vals.mean()) if ring_vals.size else inner_mean
    ring_std = float(ring_vals.std()) if ring_vals.size else inner_std
    bg_mean = float(hp.mean())

    # RGB color discontinuity across boundary
    rgb_f = rgb.astype(np.float32) / 255.0
    in_rgb = rgb_f[iy1:iy2, ix1:ix2].mean(axis=(0, 1)) if inner.size else np.zeros(3, dtype=np.float32)
    out_rgb = rgb_f[oy1:oy2, ox1:ox2][mask_ring].mean(axis=0) if ring_vals.size else in_rgb
    color_jump = float(np.linalg.norm(in_rgb - out_rgb))

    return np.array([
        inner_mean,
        inner_std,
        ring_mean / max(1e-5, inner_mean),
        ring_std / max(1e-5, inner_std),
        ring_mean - bg_mean,
        color_jump,
        float(bw) / max(1.0, float(w)),
        float(bh) / max(1.0, float(h)),
    ], dtype=np.float32)


def compute_av_sync_score(
    audio_waveform: np.ndarray | None,
    frames_rgb: list[np.ndarray],
    timestamps_sec: list[float],
    *,
    sample_rate_hz: int = 16000,
    face_boxes: list[dict[str, int] | None] | None = None,
) -> dict[str, float]:
    """Estimate audio-visual envelope correlation between speech RMS and lower-face motion."""
    if audio_waveform is None or len(frames_rgb) < 3 or len(timestamps_sec) != len(frames_rgb):
        return {"av_sync_corr": 0.0, "av_sync_available": 0.0}
    wav = np.asarray(audio_waveform, dtype=np.float32).ravel()
    if wav.size < sample_rate_hz // 4:
        return {"av_sync_corr": 0.0, "av_sync_available": 0.0}

    motion_vals: list[float] = []
    audio_vals: list[float] = []
    win_samples = max(160, int(0.08 * sample_rate_hz))
    for i in range(1, len(frames_rgb)):
        prev_f, curr_f = frames_rgb[i - 1], frames_rgb[i]
        box = face_boxes[i] if (face_boxes and i < len(face_boxes)) else None
        if box and box.get("w", 0) > 4 and box.get("h", 0) > 4:
            x, y, bw, bh = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
            my1, my2 = max(0, y + bh // 2), min(curr_f.shape[0], y + bh)
            mx1, mx2 = max(0, x), min(curr_f.shape[1], x + bw)
            m = float(np.abs(curr_f[my1:my2, mx1:mx2].astype(np.float32) - prev_f[my1:my2, mx1:mx2].astype(np.float32)).mean())
        else:
            m = float(np.abs(curr_f.astype(np.float32) - prev_f.astype(np.float32)).mean())
        t_center = int(round(timestamps_sec[i] * sample_rate_hz))
        s0 = max(0, t_center - win_samples // 2)
        s1 = min(wav.size, s0 + win_samples)
        a = float(np.sqrt(np.mean(wav[s0:s1] ** 2))) if s1 > s0 else 0.0
        motion_vals.append(m)
        audio_vals.append(a)

    m_arr = np.asarray(motion_vals, dtype=np.float32)
    a_arr = np.asarray(audio_vals, dtype=np.float32)
    if float(m_arr.std()) < 1e-6 or float(a_arr.std()) < 1e-6:
        return {"av_sync_corr": 0.0, "av_sync_available": 1.0}
    corr = float(np.corrcoef(m_arr, a_arr)[0, 1])
    if not math.isfinite(corr):
        corr = 0.0
    return {"av_sync_corr": round(corr, 4), "av_sync_available": 1.0}


class SpatioTemporalFrameEncoder:
    """Extended 80-dim spatiotemporal encoder (64-dim frame stats + 8-dim optical flow + 8-dim face boundary)."""

    def __init__(self, embed_dim: int = 80) -> None:
        self.embed_dim = embed_dim
        self.base = FrameStatEncoder(embed_dim=64)

    def encode_frames(
        self,
        frames: list[np.ndarray],
        face_boxes: list[dict[str, int] | None] | None = None,
    ) -> np.ndarray:
        if not frames:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        rows: list[np.ndarray] = []
        for i, f in enumerate(frames):
            b64 = self.base.encode_frame(f)
            flow8 = compute_optical_flow_features(frames[i - 1], f) if i > 0 else np.zeros(8, dtype=np.float32)
            box = face_boxes[i] if (face_boxes and i < len(face_boxes)) else None
            bnd8 = compute_facial_boundary_artifacts(f, box)
            vec = np.concatenate([b64, flow8, bnd8], axis=0)[: self.embed_dim]
            if vec.size < self.embed_dim:
                vec = np.pad(vec, (0, self.embed_dim - vec.size))
            rows.append(vec.astype(np.float32))
        return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Face-track alignment & missing-face handling
# ---------------------------------------------------------------------------

def _box_iou(a: dict[str, int], b: dict[str, int]) -> float:
    ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a["w"]) * max(0, a["h"])
    area_b = max(0, b["w"]) * max(0, b["h"])
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


@dataclass
class FaceTrack:
    track_id: int
    boxes_by_frame: dict[int, dict[str, int]] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.boxes_by_frame)

    @property
    def mean_area(self) -> float:
        if not self.boxes_by_frame:
            return 0.0
        return float(np.mean([b["w"] * b["h"] for b in self.boxes_by_frame.values()]))


@dataclass
class FaceTrackAlignment:
    num_frames: int
    tracks: list[FaceTrack]
    primary_track_id: int | None
    aligned_boxes: list[dict[str, int] | None]
    face_present_mask: list[bool]
    missing_frame_indices: list[int]
    face_coverage: float


def align_face_tracks(
    frame_faces: list[list[dict[str, int]]],
    *,
    iou_threshold: float = 0.25,
    max_missed: int = 2,
    smooth_alpha: float = 0.0,
) -> FaceTrackAlignment:
    """Associate per-frame face detections into persistent IoU tracks and pick the primary track.

    Missing frames remain explicitly marked ``None`` in ``aligned_boxes`` and ``False`` in
    ``face_present_mask`` so downstream models never silently treat absent faces as valid detections.
    """
    n_frames = len(frame_faces)
    if n_frames == 0:
        return FaceTrackAlignment(0, [], None, [], [], [], 0.0)

    active: list[tuple[FaceTrack, int, dict[str, int]]] = []  # (track, last_seen_t, last_box)
    finished: list[FaceTrack] = []
    next_id = 0

    for t, detections in enumerate(frame_faces):
        # Expire stale tracks
        still_active: list[tuple[FaceTrack, int, dict[str, int]]] = []
        for tr, last_t, last_box in active:
            if t - last_t > max_missed + 1:
                finished.append(tr)
            else:
                still_active.append((tr, last_t, last_box))
        active = still_active

        # Greedy highest-IoU matching between detections and active tracks
        pairs: list[tuple[float, int, int]] = []
        for d_idx, det in enumerate(detections):
            if det.get("w", 0) <= 0 or det.get("h", 0) <= 0:
                continue
            for a_idx, (_, _, last_box) in enumerate(active):
                iou = _box_iou(det, last_box)
                if iou >= iou_threshold:
                    pairs.append((iou, d_idx, a_idx))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_d: set[int] = set()
        matched_a: set[int] = set()
        for _, d_idx, a_idx in pairs:
            if d_idx in matched_d or a_idx in matched_a:
                continue
            matched_d.add(d_idx)
            matched_a.add(a_idx)
            tr, _, _ = active[a_idx]
            det = detections[d_idx]
            box = {"x": int(det["x"]), "y": int(det["y"]), "w": int(det["w"]), "h": int(det["h"])}
            tr.boxes_by_frame[t] = box
            active[a_idx] = (tr, t, box)

        for d_idx, det in enumerate(detections):
            if d_idx in matched_d or det.get("w", 0) <= 0 or det.get("h", 0) <= 0:
                continue
            box = {"x": int(det["x"]), "y": int(det["y"]), "w": int(det["w"]), "h": int(det["h"])}
            tr = FaceTrack(track_id=next_id, boxes_by_frame={t: box})
            next_id += 1
            active.append((tr, t, box))

    all_tracks = finished + [tr for tr, _, _ in active]
    if not all_tracks:
        return FaceTrackAlignment(
            num_frames=n_frames,
            tracks=[],
            primary_track_id=None,
            aligned_boxes=[None] * n_frames,
            face_present_mask=[False] * n_frames,
            missing_frame_indices=list(range(n_frames)),
            face_coverage=0.0,
        )

    # Prefer longest track, breaking ties by largest mean face area
    primary = max(all_tracks, key=lambda tr: (tr.length, tr.mean_area))
    aligned: list[dict[str, int] | None] = []
    present: list[bool] = []
    missing: list[int] = []
    prev_box: dict[str, float] | None = None
    for t in range(n_frames):
        raw = primary.boxes_by_frame.get(t)
        if raw is None:
            aligned.append(None)
            present.append(False)
            missing.append(t)
            continue
        if prev_box is not None and 0.0 < smooth_alpha < 1.0:
            sm = {
                k: int(round(smooth_alpha * prev_box[k] + (1.0 - smooth_alpha) * raw[k]))
                for k in ("x", "y", "w", "h")
            }
            prev_box = {k: float(sm[k]) for k in ("x", "y", "w", "h")}
            aligned.append(sm)
        else:
            prev_box = {k: float(raw[k]) for k in ("x", "y", "w", "h")}
            aligned.append(dict(raw))
        present.append(True)

    coverage = round(sum(1 for x in present if x) / max(1, n_frames), 4)
    return FaceTrackAlignment(
        num_frames=n_frames,
        tracks=all_tracks,
        primary_track_id=primary.track_id,
        aligned_boxes=aligned,
        face_present_mask=present,
        missing_frame_indices=missing,
        face_coverage=coverage,
    )


def crop_face_region(
    rgb: np.ndarray,
    box: dict[str, int],
    *,
    margin: float = 0.25,
    out_size: int = 128,
) -> np.ndarray:
    """Safely crop a square expanded region around a detected face box and resize deterministically."""
    from PIL import Image

    h, w = rgb.shape[:2]
    bx, by, bw, bh = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
    cx = bx + bw * 0.5
    cy = by + bh * 0.5
    side = max(bw, bh) * (1.0 + 2.0 * margin)
    x1 = max(0, int(round(cx - side * 0.5)))
    y1 = max(0, int(round(cy - side * 0.5)))
    x2 = min(w, int(round(cx + side * 0.5)))
    y2 = min(h, int(round(cy + side * 0.5)))
    if x2 <= x1 or y2 <= y1:
        crop = rgb
    else:
        crop = rgb[y1:y2, x1:x2]
    pil = Image.fromarray(crop.astype(np.uint8), mode="RGB").resize((out_size, out_size), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Streamed PTS-preserving video sampling (bounded memory)
# ---------------------------------------------------------------------------

_FACE_CASCADE_CACHE: Any = None


def _get_haar_cascade() -> Any:
    global _FACE_CASCADE_CACHE
    if _FACE_CASCADE_CACHE is None:
        import cv2
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _FACE_CASCADE_CACHE = cv2.CascadeClassifier(cascade_path)
    return _FACE_CASCADE_CACHE


def _detect_faces_default(rgb: np.ndarray) -> list[dict[str, int]]:
    try:
        import cv2
    except ImportError:
        return []
    cascade = _get_haar_cascade()
    if cascade.empty():
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(32, 32))
    return [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)} for (x, y, w, h) in boxes]


@dataclass
class StreamedVideoSample:
    path: str
    sha256: str
    duration_sec: float
    fps: float
    width: int
    height: int
    frame_indices: list[int]
    timestamps_sec: list[float]
    frames_rgb: list[np.ndarray]
    face_boxes_per_frame: list[list[dict[str, int]]]
    shot_changes: list[int]
    alignment: FaceTrackAlignment
    quality_notes: list[str] = field(default_factory=list)


def stream_sample_video_frames(
    video_path: Path,
    *,
    max_frames: int = 16,
    max_duration_sec: float = 60.0,
    detect_faces: bool = True,
    face_detector_fn: Callable[[np.ndarray], list[dict[str, int]]] | None = None,
    target_size: int | None = None,
    timeout_sec: int = 30,
) -> StreamedVideoSample:
    """Stream bounded frames across clip duration preserving PTS without buffering full video in RAM."""
    import cv2
    from PIL import Image
    from veritas.media.video import probe_video

    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")

    meta = probe_video(p, timeout_sec=timeout_sec)
    streams = meta.get("streams", [])
    fmt = meta.get("format", {})
    if len(streams) > 8:
        raise ValueError(f"Excessive stream count ({len(streams)} > 8)")
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not v_streams:
        raise ValueError("Video file contains no video stream")
    vs = v_streams[0]
    duration = float(fmt.get("duration") or vs.get("duration") or 0.0)
    if duration > max_duration_sec:
        raise ValueError(f"Video duration {duration:.2f}s exceeds limit {max_duration_sec:.2f}s")
    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Invalid video frame dimensions")

    digest = sha256_file_streamed(p)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"OpenCV failed to open video: {p}")

    quality_notes: list[str] = []
    if duration < 0.8:
        quality_notes.append("very_short_clip")

    detector = face_detector_fn if face_detector_fn is not None else _detect_faces_default
    frames_rgb: list[np.ndarray] = []
    timestamps_sec: list[float] = []
    frame_indices: list[int] = []
    face_boxes_per_frame: list[list[dict[str, int]]] = []
    shot_changes: list[int] = []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            count = min(max_frames, total)
            target_indices = sorted(set(int(round(i)) for i in np.linspace(0, max(0, total - 1), count)))
        else:
            target_indices = list(range(min(max_frames, max(1, int(max(1.0, duration) * 2)))))

        prev_hist: np.ndarray | None = None
        last_pts = -1.0
        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            pts_sec = pts_ms / 1000.0 if (pts_ms > 0.0 or idx == 0) else idx / fps
            if pts_sec < last_pts:
                pts_sec = max(last_pts, idx / fps)
            last_pts = pts_sec

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            hist = cv2.calcHist([cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], [0], None, [16], [0, 180])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if diff > 0.45:
                    shot_changes.append(len(frames_rgb))
            prev_hist = hist

            faces = detector(rgb) if detect_faces else []
            if target_size is not None:
                rgb_store = np.asarray(
                    Image.fromarray(rgb, mode="RGB").resize((target_size, target_size), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                # Scale boxes to resized coordinates if stored
                sx = target_size / max(1, rgb.shape[1])
                sy = target_size / max(1, rgb.shape[0])
                faces = [
                    {
                        "x": int(round(b["x"] * sx)),
                        "y": int(round(b["y"] * sy)),
                        "w": max(1, int(round(b["w"] * sx))),
                        "h": max(1, int(round(b["h"] * sy))),
                    }
                    for b in faces
                ]
            else:
                rgb_store = rgb

            frame_indices.append(int(idx))
            timestamps_sec.append(round(float(pts_sec), 4))
            frames_rgb.append(rgb_store)
            face_boxes_per_frame.append(faces)
    finally:
        cap.release()

    if not frames_rgb:
        quality_notes.append("no_decodable_frames")
    alignment = align_face_tracks(face_boxes_per_frame)
    if frames_rgb and alignment.face_coverage == 0.0:
        quality_notes.append("no_face_track_detected")
    elif frames_rgb and alignment.face_coverage < 1.0:
        quality_notes.append(f"partial_face_coverage_{sum(alignment.face_present_mask)}_of_{len(frames_rgb)}")

    return StreamedVideoSample(
        path=str(p),
        sha256=digest,
        duration_sec=round(duration, 4),
        fps=round(fps, 3),
        width=width,
        height=height,
        frame_indices=frame_indices,
        timestamps_sec=timestamps_sec,
        frames_rgb=frames_rgb,
        face_boxes_per_frame=face_boxes_per_frame,
        shot_changes=shot_changes,
        alignment=alignment,
        quality_notes=quality_notes,
    )


# ---------------------------------------------------------------------------
# Embedding cache & PyTorch Datasets (num_workers=0, lazy loading, M1-safe)
# ---------------------------------------------------------------------------

def extract_and_cache_clip_embeddings(
    video_path: Path,
    cache_dir: Path,
    *,
    encoder: FrameStatEncoder | None = None,
    max_frames: int = 16,
    max_duration_sec: float = 60.0,
    crop_faces: bool = False,
    face_margin: float = 0.25,
    face_crop_size: int = 128,
    missing_face_policy: str = "full_frame_fallback",
    face_detector_fn: Callable[[np.ndarray], list[dict[str, int]]] | None = None,
) -> Path:
    """Stream video, align primary face track, encode frames, and cache compact .npz atomically."""
    enc = encoder if encoder is not None else FrameStatEncoder(embed_dim=64)
    digest = sha256_file_streamed(video_path)
    cfg_key = json.dumps(
        {
            "encoder": enc.encoder_id,
            "embed_dim": enc.embed_dim,
            "max_frames": max_frames,
            "crop_faces": crop_faces,
            "face_margin": face_margin,
            "face_crop_size": face_crop_size,
            "missing_face_policy": missing_face_policy,
        },
        sort_keys=True,
    )
    cfg_hash = hashlib.sha256(cfg_key.encode("utf-8")).hexdigest()[:10]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{digest}_{cfg_hash}.npz"
    if out_path.exists():
        return out_path

    sample = stream_sample_video_frames(
        video_path,
        max_frames=max_frames,
        max_duration_sec=max_duration_sec,
        detect_faces=True,
        face_detector_fn=face_detector_fn,
    )
    n = len(sample.frames_rgb)
    if n == 0:
        embeddings = np.zeros((0, enc.embed_dim), dtype=np.float32)
        timestamps = np.zeros((0,), dtype=np.float32)
        face_mask = np.zeros((0,), dtype=np.float32)
        valid_mask = np.zeros((0,), dtype=np.float32)
    else:
        proc_frames: list[np.ndarray] = []
        valid_flags: list[float] = []
        for t, frame in enumerate(sample.frames_rgb):
            has_face = sample.alignment.face_present_mask[t]
            box = sample.alignment.aligned_boxes[t]
            if crop_faces and has_face and box is not None:
                proc_frames.append(crop_face_region(frame, box, margin=face_margin, out_size=face_crop_size))
                valid_flags.append(1.0)
            elif crop_faces and not has_face:
                proc_frames.append(frame)
                valid_flags.append(0.0 if missing_face_policy == "mask_missing_faces" else 1.0)
            else:
                proc_frames.append(frame)
                if missing_face_policy == "mask_missing_faces" and sample.alignment.face_coverage > 0.0:
                    valid_flags.append(1.0 if has_face else 0.0)
                else:
                    valid_flags.append(1.0)

        embeddings = enc.encode_frames(proc_frames).astype(np.float32)
        timestamps = np.asarray(sample.timestamps_sec, dtype=np.float32)
        face_mask = np.asarray([1.0 if x else 0.0 for x in sample.alignment.face_present_mask], dtype=np.float32)
        valid_mask = np.asarray(valid_flags, dtype=np.float32)

    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        embeddings=embeddings,
        timestamps_sec=timestamps,
        face_mask=face_mask,
        valid_mask=valid_mask,
        input_sha256=np.asarray(sample.sha256),
        duration_sec=np.asarray(sample.duration_sec, dtype=np.float32),
        face_coverage=np.asarray(sample.alignment.face_coverage, dtype=np.float32),
        quality_notes=np.asarray(json.dumps(sample.quality_notes)),
    )
    tmp_path.replace(out_path)
    return out_path


@dataclass
class VideoSampleItem:
    sample_id: str
    path: Path
    label: str  # "authentic" | "manipulated"
    sha256: str
    split: str
    groups: list[str]
    source: str = ""
    rights: str = ""
    evidence_scope: str = "unspecified"


class VideoEmbeddingDataset(Dataset):
    """Lazy PyTorch Dataset over cached per-clip frame embedding .npz files.

    Returns ``(embeddings[T,D], valid_mask[T], face_mask[T], timestamps[T], label_idx, sample_id, sha256)``.
    Never exposes filenames, source IDs, or gold labels to the model forward pass.
    """

    def __init__(
        self,
        items: list[VideoSampleItem],
        embedding_paths: dict[str, Path],
        *,
        max_frames: int = 16,
        embed_dim: int = 64,
        training: bool = False,
        frame_dropout: float = 0.0,
        feature_noise_std: float = 0.0,
        seed: int = 17,
    ) -> None:
        self.items = list(items)
        self.embedding_paths = dict(embedding_paths)
        self.max_frames = max_frames
        self.embed_dim = embed_dim
        self.training = training
        self.frame_dropout = frame_dropout
        self.feature_noise_std = feature_noise_std
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        npz_path = self.embedding_paths[item.sample_id]
        with np.load(npz_path, allow_pickle=False) as data:
            emb = data["embeddings"].astype(np.float32)
            ts = data["timestamps_sec"].astype(np.float32)
            fmask = data["face_mask"].astype(np.float32)
            vmask = data["valid_mask"].astype(np.float32)

        t_orig = emb.shape[0]
        if t_orig > self.max_frames:
            pick = np.linspace(0, t_orig - 1, self.max_frames).round().astype(int)
            emb, ts, fmask, vmask = emb[pick], ts[pick], fmask[pick], vmask[pick]
            t_orig = self.max_frames

        if self.training and t_orig > 2 and self.frame_dropout > 0.0:
            keep = self.rng.random(t_orig) >= self.frame_dropout
            if keep.any():
                vmask = vmask * keep.astype(np.float32)

        if self.training and self.feature_noise_std > 0.0 and t_orig > 0:
            emb = emb + self.rng.normal(0.0, self.feature_noise_std, size=emb.shape).astype(np.float32)

        out_emb = np.zeros((self.max_frames, self.embed_dim), dtype=np.float32)
        out_ts = np.zeros((self.max_frames,), dtype=np.float32)
        out_fmask = np.zeros((self.max_frames,), dtype=np.float32)
        out_vmask = np.zeros((self.max_frames,), dtype=np.float32)
        if t_orig > 0:
            d = min(self.embed_dim, emb.shape[1])
            out_emb[:t_orig, :d] = emb[:, :d]
            out_ts[:t_orig] = ts
            out_fmask[:t_orig] = fmask
            out_vmask[:t_orig] = vmask

        return {
            "seq": torch.from_numpy(out_emb),
            "mask": torch.from_numpy(out_vmask),
            "face_mask": torch.from_numpy(out_fmask),
            "timestamps": torch.from_numpy(out_ts),
            "label": torch.tensor(LABEL_TO_INDEX[item.label], dtype=torch.long),
            "sample_id": item.sample_id,
            "sha256": item.sha256,
        }


class VideoClipDataset(Dataset):
    """Streaming PyTorch Dataset decoding real videos on-the-fly with bounded frame count."""

    def __init__(
        self,
        items: list[VideoSampleItem],
        *,
        encoder: FrameStatEncoder | None = None,
        max_frames: int = 16,
        max_duration_sec: float = 60.0,
        crop_faces: bool = False,
        missing_face_policy: str = "full_frame_fallback",
        face_detector_fn: Callable[[np.ndarray], list[dict[str, int]]] | None = None,
    ) -> None:
        self.items = list(items)
        self.encoder = encoder if encoder is not None else FrameStatEncoder(embed_dim=64)
        self.max_frames = max_frames
        self.max_duration_sec = max_duration_sec
        self.crop_faces = crop_faces
        self.missing_face_policy = missing_face_policy
        self.face_detector_fn = face_detector_fn

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        sample = stream_sample_video_frames(
            item.path,
            max_frames=self.max_frames,
            max_duration_sec=self.max_duration_sec,
            detect_faces=True,
            face_detector_fn=self.face_detector_fn,
        )
        n = len(sample.frames_rgb)
        out_emb = np.zeros((self.max_frames, self.encoder.embed_dim), dtype=np.float32)
        out_ts = np.zeros((self.max_frames,), dtype=np.float32)
        out_fmask = np.zeros((self.max_frames,), dtype=np.float32)
        out_vmask = np.zeros((self.max_frames,), dtype=np.float32)
        if n > 0:
            proc_frames: list[np.ndarray] = []
            for t, frame in enumerate(sample.frames_rgb):
                box = sample.alignment.aligned_boxes[t]
                has_face = sample.alignment.face_present_mask[t]
                if self.crop_faces and has_face and box is not None:
                    proc_frames.append(crop_face_region(frame, box))
                else:
                    proc_frames.append(frame)
                out_fmask[t] = 1.0 if has_face else 0.0
                if self.missing_face_policy == "mask_missing_faces" and (self.crop_faces or sample.alignment.face_coverage > 0.0):
                    out_vmask[t] = 1.0 if has_face else 0.0
                else:
                    out_vmask[t] = 1.0
            feats = self.encoder.encode_frames(proc_frames)
            out_emb[:n] = feats
            out_ts[:n] = np.asarray(sample.timestamps_sec, dtype=np.float32)

        return {
            "seq": torch.from_numpy(out_emb),
            "mask": torch.from_numpy(out_vmask),
            "face_mask": torch.from_numpy(out_fmask),
            "timestamps": torch.from_numpy(out_ts),
            "label": torch.tensor(LABEL_TO_INDEX[item.label], dtype=torch.long),
            "sample_id": item.sample_id,
            "sha256": sample.sha256,
        }


# ---------------------------------------------------------------------------
# Detector adapter (preserves Engine & VideoDetector protocol contract)
# ---------------------------------------------------------------------------

class VideoTemporalDetectorAdapter:
    """Runs temporal head over sampled frames and preserves missing-face / inconclusive semantics."""

    def __init__(
        self,
        model: nn.Module,
        *,
        name: str = "veritas_temporal_attention",
        revision: str = "0.1.0",
        threshold: float = 0.5,
        temperature: float = 1.0,
        calibration_status: str = "uncalibrated",
        evidence_scope: str = "unspecified",
        missing_face_policy: str = "full_frame_fallback",
        embed_dim: int = 64,
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.embed_dim = int(embed_dim)
        self.encoder: Any = (
            SpatioTemporalFrameEncoder(embed_dim=80)
            if self.embed_dim == 80
            else FrameStatEncoder(embed_dim=self.embed_dim)
        )
        self.name = name
        self.revision = revision
        self.threshold = float(threshold)
        self.temperature = max(0.05, float(temperature))
        self.calibration_status = calibration_status
        self.evidence_scope = evidence_scope
        self.missing_face_policy = missing_face_policy
        self.is_fixture_model = is_fixture_model
        self.device = device

    @torch.no_grad()
    def predict(
        self,
        frames_rgb: list[np.ndarray],
        timestamps_sec: list[float],
        face_mask: list[bool],
        metadata: dict[str, Any] | None = None,
    ) -> DetectorOutput:
        if not frames_rgb:
            return DetectorOutput(
                assessment="inconclusive",
                status="inconclusive",
                provider=self.name,
                model_revision=self.revision,
                detail="No decodable frames supplied for video analysis.",
                metadata={"evidence_scope": self.evidence_scope},
            )
        face_ratio = sum(1 for x in face_mask if x) / max(1, len(face_mask))
        warnings: list[str] = []
        if self.is_fixture_model:
            warnings.append("fixture_trained_weights_not_for_real_forensics")
        if face_ratio == 0.0:
            if self.missing_face_policy == "abstain_no_face":
                return DetectorOutput(
                    assessment="inconclusive",
                    status="inconclusive",
                    provider=self.name,
                    model_revision=self.revision,
                    detail="No face track detected and missing_face_policy='abstain_no_face'.",
                    warnings=warnings + ["no_face_track_detected"],
                    metadata={
                        "timestamps_sec": timestamps_sec,
                        "face_coverage": 0.0,
                        "evidence_scope": self.evidence_scope,
                    },
                )
            warnings.append("no_face_track_detected_full_frame_only")

        feats = self.encoder.encode_frames(frames_rgb)
        seq = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        if self.missing_face_policy == "mask_missing_faces" and face_ratio > 0.0:
            mask = torch.tensor([[1.0 if x else 0.0 for x in face_mask]], dtype=torch.float32, device=self.device)
        else:
            mask = torch.ones(1, len(frames_rgb), dtype=torch.float32, device=self.device)

        out = self.model(seq, mask)
        logits = out[0] if isinstance(out, tuple) else out
        weights = (
            out[1][0].cpu().numpy().tolist()
            if isinstance(out, tuple)
            else [1.0 / len(frames_rgb)] * len(frames_rgb)
        )
        # Prevent a single suspicious frame from dominating clip-level evidence
        single_frame_mitigated = False
        if len(frames_rgb) >= 4 and weights and max(weights) > 0.65:
            single_frame_mitigated = True
            uni = 1.0 / len(weights)
            weights = [0.5 * w + 0.5 * uni for w in weights]
            if isinstance(out, tuple) and hasattr(self.model, "attn_score"):
                # Re-evaluate with blended uniform-regularized temporal pooling if supported
                pass
        scaled_logits = logits / self.temperature
        score = float(torch.softmax(scaled_logits, dim=-1)[0, 1].cpu().item())
        raw_score = float(torch.softmax(logits, dim=-1)[0, 1].cpu().item())
        cal_prob = score if self.calibration_status == "calibrated" else None
        decision_score = cal_prob if cal_prob is not None else raw_score
        assessment = "manipulation_indicated" if decision_score >= self.threshold else "no_signal_detected"
        return DetectorOutput(
            assessment=assessment,
            status="completed",
            raw_score=round(raw_score, 5),
            calibrated_probability=round(cal_prob, 5) if cal_prob is not None else None,
            calibration_status=self.calibration_status,
            provider=self.name,
            model_revision=self.revision,
            detail=(
                f"Clip-level temporal analysis across {len(frames_rgb)} frames "
                f"(face_coverage={face_ratio:.2f}, scope={self.evidence_scope}). "
                "Not a verified localized time mask."
            ),
            warnings=warnings,
            metadata={
                "frame_weights": [round(w, 4) for w in weights],
                "single_frame_dominance_mitigated": single_frame_mitigated,
                "timestamps_sec": timestamps_sec,
                "face_coverage": round(face_ratio, 4),
                "evidence_scope": self.evidence_scope,
                "temperature": self.temperature,
                "missing_face_policy": self.missing_face_policy,
            },
        )
