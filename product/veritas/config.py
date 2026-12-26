"""Runtime configuration and safe local defaults for Veritas."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ProfileName = Literal["offline", "hybrid"]
FusionPolicyName = Literal["evidence_only", "always_included", "relevance_gated"]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _default_product_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    profile: ProfileName = "offline"
    bind_host: str = "127.0.0.1"
    bind_port: int = 8000
    data_dir: Path = field(default_factory=lambda: _default_product_root() / ".cache" / "veritas")
    model_dir: Path = field(default_factory=lambda: _default_product_root() / ".cache" / "models")
    memory_budget_mb: int = 2048
    request_timeout_sec: int = 60
    max_upload_mb: int = 25
    max_video_sec: float = 60.0
    max_audio_sec: float = 120.0
    max_image_pixels: int = 16_000_000
    max_video_frames: int = 16
    retention_minutes: int = 60
    allow_public_fetch: bool = False
    allowed_public_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ("http://127.0.0.1:5173", "http://localhost:5173")
    api_token: str | None = None
    fusion_policy: FusionPolicyName = "evidence_only"
    device: str = "cpu"
    rate_limit_per_min: int = 60
    max_job_retries: int = 2
    job_poll_interval_ms: int = 500
    include_fixtures: bool = False

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.data_dir / "veritas.sqlite"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def is_offline(self) -> bool:
        return self.profile == "offline"

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        root = _default_product_root()
        profile_raw = str(overrides.pop("profile", os.environ.get("VERITAS_PROFILE", "offline"))).lower()
        profile: ProfileName = "hybrid" if profile_raw == "hybrid" else "offline"
        origins_raw = os.environ.get("VERITAS_ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
        origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())
        hosts_raw = os.environ.get("VERITAS_ALLOWED_PUBLIC_HOSTS", "")
        hosts = tuple(h.strip().lower() for h in hosts_raw.split(",") if h.strip())
        policy_raw = str(
            overrides.pop("fusion_policy", os.environ.get("VERITAS_FUSION_POLICY", "evidence_only"))
        ).lower()
        policy: FusionPolicyName = (
            policy_raw if policy_raw in ("evidence_only", "always_included", "relevance_gated") else "evidence_only"  # type: ignore[assignment]
        )
        kwargs: dict[str, object] = {
            "profile": profile,
            "bind_host": os.environ.get("VERITAS_BIND_HOST", "127.0.0.1"),
            "bind_port": _env_int("VERITAS_BIND_PORT", 8000),
            "data_dir": Path(os.environ.get("VERITAS_DATA_DIR", str(root / ".cache" / "veritas"))),
            "model_dir": Path(os.environ.get("VERITAS_MODEL_DIR", str(root / ".cache" / "models"))),
            "memory_budget_mb": _env_int("VERITAS_MEMORY_BUDGET_MB", 2048),
            "request_timeout_sec": _env_int("VERITAS_REQUEST_TIMEOUT_SEC", 60),
            "max_upload_mb": _env_int("VERITAS_MAX_UPLOAD_MB", 25),
            "max_video_sec": float(os.environ.get("VERITAS_MAX_VIDEO_SEC", "60")),
            "max_audio_sec": float(os.environ.get("VERITAS_MAX_AUDIO_SEC", "120")),
            "max_image_pixels": _env_int("VERITAS_MAX_IMAGE_PIXELS", 16_000_000),
            "retention_minutes": _env_int("VERITAS_RETENTION_MINUTES", 60),
            "allow_public_fetch": _env_bool("VERITAS_ALLOW_PUBLIC_FETCH", False),
            "allowed_public_hosts": hosts,
            "allowed_origins": origins,
            "api_token": os.environ.get("VERITAS_API_TOKEN") or None,
            "fusion_policy": policy,
            "device": os.environ.get("VERITAS_DEVICE", "cpu"),
            "rate_limit_per_min": _env_int("VERITAS_RATE_LIMIT_PER_MIN", 60),
        }
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]
