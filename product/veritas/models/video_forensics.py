"""Video forensics models: masked temporal pooling baseline and attention temporal head (N25/S08)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from veritas.contracts import DetectorOutput
from veritas.models.image_forensics import prepare_image_branches


class TemporalPoolingHead(nn.Module):
    """Masked mean+max temporal pooling baseline over per-frame embeddings."""

    def __init__(self, embed_dim: int = 64, num_classes: int = 2) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, D), mask: (B, T) bool/float (1 = valid frame)
        m = mask.unsqueeze(-1).to(seq.dtype)
        denom = m.sum(dim=1).clamp(min=1.0)
        mean_pool = (seq * m).sum(dim=1) / denom
        masked_for_max = seq.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        max_pool = torch.where(denom > 0, max_pool, torch.zeros_like(max_pool))
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))


class TemporalAttentionHead(nn.Module):
    """Original lightweight masked temporal attention head over frame embeddings."""

    def __init__(self, embed_dim: int = 64, hidden_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.frame_enc = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.delta_proj = nn.Linear(embed_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: (B, T, D), mask: (B, T)
        h = self.frame_enc(seq)
        scores = self.attn_score(h).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1) * mask.to(seq.dtype)
        w_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = weights / w_sum
        ctx = torch.bmm(weights.unsqueeze(1), h).squeeze(1)

        # Second-order temporal difference summary (inspired by N25)
        if seq.size(1) > 1:
            diffs = (seq[:, 1:, :] - seq[:, :-1, :]).abs()
            pair_mask = (mask[:, 1:] * mask[:, :-1]).unsqueeze(-1).to(seq.dtype)
            d_mean = (diffs * pair_mask).sum(dim=1) / pair_mask.sum(dim=1).clamp(min=1.0)
        else:
            d_mean = torch.zeros(seq.size(0), seq.size(2), device=seq.device, dtype=seq.dtype)
        d_feat = self.delta_proj(d_mean)
        logits = self.classifier(torch.cat([ctx, d_feat], dim=-1))
        return logits, weights


class FrameStatEncoder:
    """Compact deterministic frame feature extractor (64-dim) for local CPU temporal modeling."""

    def __init__(self, embed_dim: int = 64) -> None:
        self.embed_dim = embed_dim

    def encode_frame(self, rgb: np.ndarray) -> np.ndarray:
        rgb_t, fft_t, hp_t = prepare_image_branches(rgb, size=64)
        # Pool 4x4 grid summaries from RGB mean, FFT energy, HP energy -> 64 dims
        r = rgb_t[0].mean(dim=0)  # (64,64)
        f = fft_t[0, 0]
        h = hp_t[0].abs().mean(dim=0)
        r_pool = torch.nn.functional.adaptive_avg_pool2d(r[None, None], (4, 4)).flatten()  # 16
        f_pool = torch.nn.functional.adaptive_avg_pool2d(f[None, None], (4, 4)).flatten()  # 16
        h_pool = torch.nn.functional.adaptive_avg_pool2d(h[None, None], (4, 4)).flatten()  # 16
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
        return vec.numpy().astype(np.float32)


class VideoTemporalDetectorAdapter:
    """Runs temporal head over sampled frames and preserves missing-face / inconclusive semantics."""

    def __init__(
        self,
        model: nn.Module,
        *,
        name: str = "veritas_temporal_attention",
        revision: str = "0.1.0",
        threshold: float = 0.5,
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.encoder = FrameStatEncoder(embed_dim=64)
        self.name = name
        self.revision = revision
        self.threshold = threshold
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
            )
        feats = np.stack([self.encoder.encode_frame(f) for f in frames_rgb], axis=0)
        seq = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        mask = torch.ones(1, len(frames_rgb), dtype=torch.float32, device=self.device)
        out = self.model(seq, mask)
        logits = out[0] if isinstance(out, tuple) else out
        weights = out[1][0].cpu().numpy().tolist() if isinstance(out, tuple) else [1.0 / len(frames_rgb)] * len(frames_rgb)
        score = float(torch.softmax(logits, dim=-1)[0, 1].cpu().item())
        face_ratio = sum(1 for x in face_mask if x) / max(1, len(face_mask))
        warnings: list[str] = []
        if self.is_fixture_model:
            warnings.append("fixture_trained_weights_not_for_real_forensics")
        if face_ratio == 0.0:
            warnings.append("no_face_track_detected_full_frame_only")
        assessment = "manipulation_indicated" if score >= self.threshold else "no_signal_detected"
        return DetectorOutput(
            assessment=assessment,
            status="completed",
            raw_score=round(score, 5),
            calibrated_probability=None,
            calibration_status="uncalibrated",
            provider=self.name,
            model_revision=self.revision,
            detail=f"Frame-level temporal analysis across {len(frames_rgb)} frames (face_coverage={face_ratio:.2f}). Not a verified localized time mask.",
            warnings=warnings,
            metadata={"frame_weights": [round(w, 4) for w in weights], "timestamps_sec": timestamps_sec, "face_coverage": face_ratio},
        )
