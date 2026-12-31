"""Image forensics models: original RGB+FFT+HighPass CNN, frozen-embedding linear probe (S20), and HF adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from veritas.contracts import DetectorOutput

# Identify previously trained CIFAKE checkpoints by their training manifest, not filenames.
_CIFAKE_MANIFEST = "d10be6d18b009e0d2571a6b1b5bd394e30ab2460609c8c997c5c0f3fb889b148"


def compute_log_fft_branch(rgb: np.ndarray) -> np.ndarray:
    """Compute centered log-magnitude 2D FFT spectrum normalized per image (S22/S27)."""
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray = gray.astype(np.float32) / 255.0
    fft = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(fft)).astype(np.float32)
    std = float(mag.std())
    if std > 1e-6:
        mag = (mag - float(mag.mean())) / std
    else:
        mag = mag - float(mag.mean())
    return mag[None, ...]  # (1, H, W)


def compute_highpass_residual(rgb: np.ndarray) -> np.ndarray:
    """Apply fixed 3x3 SRM-inspired Laplacian high-pass filter per channel (S27)."""
    x = rgb.astype(np.float32) / 255.0
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    center = pad[1:-1, 1:-1]
    hp = (
        4.0 * center
        - pad[:-2, 1:-1]
        - pad[2:, 1:-1]
        - pad[1:-1, :-2]
        - pad[1:-1, 2:]
    )
    hp = np.clip(hp * 2.0, -3.0, 3.0).astype(np.float32)
    return np.transpose(hp, (2, 0, 1))  # (3, H, W)


def prepare_image_branches(rgb: np.ndarray, size: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resize deterministically via PIL and return (rgb_t, fft_t, hp_t) tensors with batch dim 1."""
    from PIL import Image

    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    rgb_t = torch.from_numpy(np.transpose(arr.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0)
    rgb_t = (rgb_t - 0.5) / 0.5
    fft_t = torch.from_numpy(compute_log_fft_branch(arr)).unsqueeze(0)
    hp_t = torch.from_numpy(compute_highpass_residual(arr)).unsqueeze(0)
    return rgb_t, fft_t, hp_t


class _ConvBranch(nn.Module):
    def __init__(self, in_channels: int, feat_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, feat_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class MultiBranchImageCNN(nn.Module):
    """Original lightweight RGB + optional log-FFT + optional high-pass residual CNN (S22/S27)."""

    def __init__(
        self,
        *,
        use_fft: bool = True,
        use_highpass: bool = True,
        feat_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_fft = use_fft
        self.use_highpass = use_highpass
        self.rgb_branch = _ConvBranch(3, feat_dim)
        total_dim = feat_dim
        if use_fft:
            self.fft_branch = _ConvBranch(1, feat_dim)
            self.fft_norm = nn.LayerNorm(feat_dim)
            total_dim += feat_dim
        if use_highpass:
            self.hp_branch = _ConvBranch(3, feat_dim)
            self.hp_norm = nn.LayerNorm(feat_dim)
            total_dim += feat_dim
        self.rgb_norm = nn.LayerNorm(feat_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
        )

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor | None = None,
        hp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = [self.rgb_norm(self.rgb_branch(rgb))]
        if self.use_fft:
            if fft is None:
                fft = torch.zeros(rgb.size(0), 1, rgb.size(2), rgb.size(3), device=rgb.device, dtype=rgb.dtype)
            feats.append(self.fft_norm(self.fft_branch(fft)))
        if self.use_highpass:
            if hp is None:
                hp = torch.zeros_like(rgb)
            feats.append(self.hp_norm(self.hp_branch(hp)))
        return self.head(torch.cat(feats, dim=1))


class _DSResBlock(nn.Module):
    """Depthwise-separable residual block with optional stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.dw_bn(self.dw(x)))
        out = self.pw_bn(self.pw(out))
        return self.act(out + self.skip(x))


class CompactDepthwiseImageCNN(nn.Module):
    """Compact original depthwise-separable residual CNN with optional FFT and high-pass stems."""

    def __init__(
        self,
        *,
        use_fft: bool = False,
        use_highpass: bool = False,
        base_channels: int = 24,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.use_fft = use_fft
        self.use_highpass = use_highpass
        self.base_channels = base_channels
        c = base_channels
        aux_c = max(8, c // 2)

        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        stem_out = c
        if use_fft:
            self.fft_stem = nn.Sequential(
                nn.Conv2d(1, aux_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(aux_c),
                nn.SiLU(inplace=True),
            )
            stem_out += aux_c
        if use_highpass:
            self.hp_stem = nn.Sequential(
                nn.Conv2d(3, aux_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(aux_c),
                nn.SiLU(inplace=True),
            )
            stem_out += aux_c

        self.fuse = (
            nn.Sequential(
                nn.Conv2d(stem_out, c, kernel_size=1, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(inplace=True),
            )
            if stem_out != c
            else nn.Identity()
        )
        self.stages = nn.Sequential(
            _DSResBlock(c, c, stride=1),
            _DSResBlock(c, c * 2, stride=2),
            _DSResBlock(c * 2, c * 2, stride=1),
            _DSResBlock(c * 2, c * 3, stride=2),
            _DSResBlock(c * 3, c * 3, stride=1),
            _DSResBlock(c * 3, c * 4, stride=2),
            _DSResBlock(c * 4, c * 4, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c * 4, 2),
        )

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor | None = None,
        hp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = [self.rgb_stem(rgb)]
        if self.use_fft:
            if fft is None:
                fft = torch.zeros(rgb.size(0), 1, rgb.size(2), rgb.size(3), device=rgb.device, dtype=rgb.dtype)
            feats.append(self.fft_stem(fft))
        if self.use_highpass:
            if hp is None:
                hp = torch.zeros_like(rgb)
            feats.append(self.hp_stem(hp))
        x = self.fuse(torch.cat(feats, dim=1) if len(feats) > 1 else feats[0])
        x = self.pool(self.stages(x)).flatten(1)
        return self.head(x)


class _ImageSEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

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
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class _SRMNoiseResidualBank(nn.Module):
    """Fixed 12-filter Steganalysis Rich Model (SRM) noise residual bank (4 kernels x 3 RGB)."""

    def __init__(self) -> None:
        super().__init__()
        # 4 classic 5x5-padded SRM forensic high-pass kernels (1st/2nd/3rd-order & square-3x3)
        k1 = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, -1, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=np.float32)
        k2 = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, -4, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=np.float32) / 4.0
        k3 = np.array([
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ], dtype=np.float32) / 4.0
        k4 = np.array([
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ], dtype=np.float32) / 12.0
        base = np.stack([k1, k2, k3, k4], axis=0)  # (4, 5, 5)
        # Repeat for each of the 3 RGB channels with groups=3 -> (12, 1, 5, 5)
        weight = np.concatenate([base, base, base], axis=0)[:, None, :, :]
        self.register_buffer("weight", torch.from_numpy(weight))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        out = F.conv2d(rgb, self.weight, padding=2, groups=3)
        return torch.clamp(out * 2.0, -3.0, 3.0)


class _DSResBlockSE(nn.Module):
    """Depthwise-separable residual block with SE attention and BN-fusion compatibility."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.se = _ImageSEBlock(out_ch) if use_se else nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.dw_bn(self.dw(x)))
        out = self.se(self.pw_bn(self.pw(out)))
        return self.act(out + self.skip(x))


class MultiScaleForensicCNN(nn.Module):
    """Multi-scale SRM noise residual + RGB + FFT forensic CNN with patch + global pooling."""

    def __init__(
        self,
        *,
        use_fft: bool = True,
        use_highpass: bool = True,
        use_srm: bool = True,
        use_se: bool = True,
        use_patch_pool: bool = True,
        base_channels: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.use_fft = use_fft
        self.use_highpass = use_highpass
        self.use_srm = use_srm
        self.use_se = use_se
        self.use_patch_pool = use_patch_pool
        self.base_channels = base_channels
        c = base_channels
        aux_c = max(12, c // 2)

        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        stem_out = c
        if use_srm:
            self.srm_bank = _SRMNoiseResidualBank()
            self.srm_stem = nn.Sequential(
                nn.Conv2d(12, aux_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(aux_c),
                nn.SiLU(inplace=True),
            )
            stem_out += aux_c
        if use_fft:
            self.fft_stem = nn.Sequential(
                nn.Conv2d(1, aux_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(aux_c),
                nn.SiLU(inplace=True),
            )
            stem_out += aux_c
        if use_highpass:
            self.hp_stem = nn.Sequential(
                nn.Conv2d(3, aux_c, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(aux_c),
                nn.SiLU(inplace=True),
            )
            stem_out += aux_c

        self.fuse = nn.Sequential(
            nn.Conv2d(stem_out, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.Sequential(
            _DSResBlockSE(c, c, stride=1, use_se=use_se),
            _DSResBlockSE(c, c * 2, stride=2, use_se=use_se),
            _DSResBlockSE(c * 2, c * 2, stride=1, use_se=use_se),
            _DSResBlockSE(c * 2, c * 3, stride=2, use_se=use_se),
            _DSResBlockSE(c * 3, c * 3, stride=1, use_se=use_se),
            _DSResBlockSE(c * 3, c * 4, stride=2, use_se=use_se),
            _DSResBlockSE(c * 4, c * 4, stride=1, use_se=use_se),
        )
        # Global mean + std (2*c*4) + optional 2x2 patch max (4*c*4)
        feat_dim = c * 4 * (6 if use_patch_pool else 2)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, c * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(c * 2, 2),
        )

    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor | None = None,
        hp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = [self.rgb_stem(rgb)]
        if self.use_srm:
            feats.append(self.srm_stem(self.srm_bank(rgb)))
        if self.use_fft:
            if fft is None:
                fft = torch.zeros(rgb.size(0), 1, rgb.size(2), rgb.size(3), device=rgb.device, dtype=rgb.dtype)
            feats.append(self.fft_stem(fft))
        if self.use_highpass:
            if hp is None:
                hp = torch.zeros_like(rgb)
            feats.append(self.hp_stem(hp))
        x = self.stages(self.fuse(torch.cat(feats, dim=1)))
        flat = x.flatten(2)
        g_mean = flat.mean(dim=-1)
        g_std = flat.var(dim=-1, unbiased=False).add(1e-6).sqrt()
        if self.use_patch_pool:
            p_max = F.adaptive_max_pool2d(x, (2, 2)).flatten(1)
            pooled = torch.cat([g_mean, g_std, p_max], dim=1)
        else:
            pooled = torch.cat([g_mean, g_std], dim=1)
        return self.head(pooled)


def build_image_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate an original image forensic architecture from a plain config dict."""
    arch = str(config.get("arch", "multibranch"))
    if arch == "multiscale_srm":
        return MultiScaleForensicCNN(
            use_fft=bool(config.get("use_fft", True)),
            use_highpass=bool(config.get("use_highpass", True)),
            use_srm=bool(config.get("use_srm", True)),
            use_se=bool(config.get("use_se", True)),
            use_patch_pool=bool(config.get("use_patch_pool", True)),
            base_channels=int(config.get("base_channels", 32)),
            dropout=float(config.get("dropout", 0.25)),
        )
    if arch == "depthwise":
        return CompactDepthwiseImageCNN(
            use_fft=bool(config.get("use_fft", False)),
            use_highpass=bool(config.get("use_highpass", False)),
            base_channels=int(config.get("base_channels", 24)),
            dropout=float(config.get("dropout", 0.25)),
        )
    return MultiBranchImageCNN(
        use_fft=bool(config.get("use_fft", True)),
        use_highpass=bool(config.get("use_highpass", True)),
        feat_dim=int(config.get("feat_dim", 32)),
        dropout=float(config.get("dropout", 0.2)),
    )


class FrozenEncoderLinearHead(nn.Module):
    """Frozen feature encoder + trainable linear probe baseline inspired by S20 (Ojha et al.)."""

    def __init__(self, embed_dim: int = 512, num_classes: int = 2) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.linear = nn.Linear(embed_dim, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(embeddings, p=2, dim=-1)
        return self.linear(normed)


class ImageCNNDetectorAdapter:
    """Implements ImageDetector contract around a trained MultiBranchImageCNN or CompactDepthwiseImageCNN."""

    def __init__(
        self,
        model: nn.Module,
        *,
        name: str = "veritas_multibranch_cnn",
        revision: str = "0.1.0",
        threshold: float = 0.5,
        temperature: float = 1.0,
        input_size: int = 128,
        calibration_status: str = "uncalibrated",
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.name = name
        self.revision = revision
        self.threshold = float(threshold)
        self.temperature = max(1e-3, float(temperature))
        self.input_size = int(input_size)
        self.training_manifest: str | None = None
        self.calibration_status = calibration_status
        self.is_fixture_model = is_fixture_model
        self.device = device

    @torch.no_grad()
    def predict_logits(self, image_rgb: np.ndarray) -> np.ndarray:
        rgb_t, fft_t, hp_t = prepare_image_branches(image_rgb, size=self.input_size)
        logits = self.model(rgb_t.to(self.device), fft_t.to(self.device), hp_t.to(self.device))
        return logits[0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, metadata: dict[str, Any] | None = None) -> DetectorOutput:
        rgb_t, fft_t, hp_t = prepare_image_branches(image_rgb, size=self.input_size)
        logits = self.model(rgb_t.to(self.device), fft_t.to(self.device), hp_t.to(self.device))
        scaled = logits / self.temperature
        probs = torch.softmax(scaled, dim=-1)[0].cpu().numpy()
        raw_probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        raw_score = float(raw_probs[1])
        cal_score = float(probs[1]) if self.calibration_status == "calibrated" else raw_score
        label: Literal["manipulation_indicated", "no_signal_detected"] = (
            "manipulation_indicated" if cal_score >= self.threshold else "no_signal_detected"
        )
        warnings = ["fixture_trained_weights_not_for_real_forensics"] if self.is_fixture_model else []
        # Never present thumbnail calibration as a validated probability for larger photos.
        outside_scope = self.training_manifest == _CIFAKE_MANIFEST and image_rgb.shape[:2] != (32, 32)
        if outside_scope:
            warnings.append("cifake_32x32_only_unreliable_on_other_resolutions")
        cal_prob = float(probs[1]) if self.calibration_status == "calibrated" and not outside_scope else None
        use_fft = bool(getattr(self.model, "use_fft", False))
        use_hp = bool(getattr(self.model, "use_highpass", False))
        return DetectorOutput(
            assessment=label,
            status="completed",
            raw_score=round(raw_score, 5),
            calibrated_probability=round(cal_prob, 5) if cal_prob is not None else None,
            calibration_status="uncalibrated" if outside_scope else self.calibration_status,
            provider=self.name,
            model_revision=self.revision,
            detail=(
                f"{type(self.model).__name__} (fft={use_fft}, hp={use_hp}, temp={self.temperature:.3f}) "
                f"evaluated on {self.input_size}x{self.input_size} resize."
            ),
            warnings=warnings,
            metadata={
                "arch": type(self.model).__name__,
                "input_size": self.input_size,
                "temperature": self.temperature,
                "threshold": self.threshold,
                "branches": {"rgb": True, "fft": use_fft, "highpass": use_hp},
            },
        )


def _fuse_eval_convolutions(model: nn.Module) -> None:
    """Fold fixed batch statistics into the loaded FP32 convolutions for inference only."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    if model.training:
        raise ValueError("Fusion requires an eval-mode inference copy")
    for module in list(model.modules()):
        if isinstance(module, (_DSResBlock, _DSResBlockSE)):
            module.dw = fuse_conv_bn_eval(module.dw, module.dw_bn)
            module.dw_bn = nn.Identity()
            module.pw = fuse_conv_bn_eval(module.pw, module.pw_bn)
            module.pw_bn = nn.Identity()
        elif isinstance(module, nn.Sequential):
            for i in range(len(module) - 1):
                conv, bn = module[i], module[i + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    module[i] = fuse_conv_bn_eval(conv, bn)
                    module[i + 1] = nn.Identity()


def load_image_detector(
    path: Path,
    *,
    name: str = "veritas_image_cnn",
    revision: str = "0.2.0",
    device: str = "cpu",
    fuse_eval: bool = False,
) -> ImageCNNDetectorAdapter:
    """Safely reload a weights_only checkpoint into an ImageCNNDetectorAdapter."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(ckpt.get("config", {}))
    model = build_image_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    if fuse_eval:
        _fuse_eval_convolutions(model.eval())
    detector = ImageCNNDetectorAdapter(
        model,
        name=name,
        revision=revision,
        threshold=float(ckpt.get("threshold", 0.5)),
        temperature=float(ckpt.get("temperature", 1.0)),
        input_size=int(cfg.get("input_size", 128)),
        calibration_status=str(ckpt.get("calibration_status", "uncalibrated")),
        is_fixture_model=bool(ckpt.get("is_fixture_model", False)),
        device=device,
    )
    detector.training_manifest = ckpt.get("manifest_sha256")
    return detector


class HFImageDetectorAdapter:
    """Optional self-hosted Hugging Face image classification adapter (loaded lazily from local cache)."""

    def __init__(self, pipeline_obj: Any, *, name: str, revision: str, threshold: float = 0.5) -> None:
        self.pipe = pipeline_obj
        self.name = name
        self.revision = revision
        self.threshold = threshold

    def predict(self, image_rgb: np.ndarray, metadata: dict[str, Any] | None = None) -> DetectorOutput:
        from PIL import Image

        img = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
        preds = self.pipe(img)
        fake_score = 0.0
        matched = False
        for item in preds:
            lbl = str(item.get("label", "")).lower()
            sc = float(item.get("score", 0.0))
            if any(k in lbl for k in ("fake", "artificial", "ai", "generated", "deepfake", "spoof")):
                fake_score = max(fake_score, sc)
                matched = True
            elif any(k in lbl for k in ("real", "human", "authentic", "natural")) and not matched:
                fake_score = 1.0 - sc
        assessment = "manipulation_indicated" if fake_score >= self.threshold else "no_signal_detected"
        return DetectorOutput(
            assessment=assessment,
            status="completed",
            raw_score=round(fake_score, 5),
            calibrated_probability=None,
            calibration_status="uncalibrated_external_prior",
            provider=self.name,
            model_revision=self.revision,
            detail=f"External pretrained image classifier raw predictions: {preds[:2]}",
            warnings=["domain_shift_possible_see_S09"],
        )
