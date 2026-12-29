"""Explicit model registry, asset manifest validation, strict profile gating, lazy loading, and rollback."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

MODEL_PROFILES: tuple[str, ...] = ("own_weights", "pretrained")
WEIGHT_ORIGINS: tuple[str, ...] = ("own_weights", "pretrained_head", "pretrained", "external_tool", "none")


@dataclass
class AssetManifest:
    asset_id: str
    task: str  # image_synthesis | video_forgery | audio_spoof | entailment | ocr | asr | clip_probe
    provider: str
    source: str
    revision: str
    license: str
    expected_sha256: str | None = None
    weight_filename: str | None = None
    weight_format: str = "safetensors"  # safetensors | torch_state_dict | tesseract | none
    supported_languages: list[str] = field(default_factory=lambda: ["en"])
    input_shape: str = "unspecified"
    preprocessing: dict[str, Any] = field(default_factory=dict)
    label_mapping: dict[str, str] = field(default_factory=dict)
    training_provenance: str = "untrained_architecture"
    calibration_status: str = "uncalibrated"
    decision_thresholds: dict[str, float] = field(default_factory=dict)
    estimated_memory_mb: int = 128
    measured_latency_ms: float | None = None
    local_only_allowed: bool = True
    is_fixture_model: bool = False
    weight_origin: str = "own_weights"  # own_weights | pretrained_head | pretrained | external_tool | none
    counts_toward_own_target: bool = True
    requires_pretrained_opt_in: bool = False

    def __post_init__(self) -> None:
        if self.weight_origin not in WEIGHT_ORIGINS:
            raise ValueError(f"Invalid weight_origin={self.weight_origin!r}; expected one of {WEIGHT_ORIGINS}")
        if self.weight_origin in ("pretrained", "pretrained_head", "external_tool", "none") or self.is_fixture_model:
            self.counts_toward_own_target = False
        if self.weight_origin in ("pretrained", "pretrained_head"):
            self.requires_pretrained_opt_in = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Thread-safe lazy model registry with integrity validation, profile isolation, memory budget, and rollback."""

    def __init__(
        self,
        model_dir: Path,
        memory_budget_mb: int = 2048,
        offline_only: bool = True,
        *,
        model_profile: str = "own_weights",
    ) -> None:
        if model_profile not in MODEL_PROFILES:
            raise ValueError(f"Invalid model_profile={model_profile!r}; expected one of {MODEL_PROFILES}")
        self.model_dir = model_dir
        self.memory_budget_mb = memory_budget_mb
        self.offline_only = offline_only
        self.model_profile = model_profile
        self._lock = threading.RLock()
        self._manifests: dict[str, AssetManifest] = {}
        self._loaders: dict[str, Callable[[AssetManifest, Path | None], Any]] = {}
        self._loaded: dict[str, Any] = {}
        self._active_by_task: dict[str, str] = {}
        self._history_by_task: dict[str, list[str]] = {}
        self._allocated_mb = 0
        self._load_errors: dict[str, str] = {}

    def register(
        self,
        manifest: AssetManifest,
        loader: Callable[[AssetManifest, Path | None], Any] | None = None,
        *,
        make_active: bool = False,
    ) -> None:
        with self._lock:
            self._manifests[manifest.asset_id] = manifest
            if loader is not None:
                self._loaders[manifest.asset_id] = loader
            if make_active or manifest.task not in self._active_by_task:
                prev = self._active_by_task.get(manifest.task)
                if prev and prev != manifest.asset_id:
                    self._history_by_task.setdefault(manifest.task, []).append(prev)
                self._active_by_task[manifest.task] = manifest.asset_id

    def set_active(self, task: str, asset_id: str) -> None:
        with self._lock:
            if asset_id not in self._manifests:
                raise KeyError(f"Unknown asset_id: {asset_id}")
            manifest = self._manifests[asset_id]
            if manifest.task != task:
                raise ValueError(f"Asset {asset_id} belongs to task {manifest.task}, not {task}")
            prev = self._active_by_task.get(task)
            if prev and prev != asset_id:
                self._history_by_task.setdefault(task, []).append(prev)
            self._active_by_task[task] = asset_id

    def rollback(self, task: str) -> str | None:
        with self._lock:
            hist = self._history_by_task.get(task, [])
            if not hist:
                return None
            prev = hist.pop()
            self._active_by_task[task] = prev
            return prev

    def resolve_weight_path(self, manifest: AssetManifest) -> Path | None:
        if not manifest.weight_filename:
            return None
        candidate = (self.model_dir / manifest.weight_filename).resolve()
        if not candidate.is_relative_to(self.model_dir.resolve()):
            raise ValueError(f"Path traversal blocked for weight {manifest.weight_filename}")
        return candidate

    def verify_asset(self, asset_id: str) -> tuple[bool, str, Path | None]:
        manifest = self._manifests.get(asset_id)
        if manifest is None:
            return False, f"Unregistered asset: {asset_id}", None
        if self.offline_only and not manifest.local_only_allowed:
            return False, f"Offline profile refuses non-local asset {asset_id}", None
        if self.model_profile == "own_weights" and (
            manifest.weight_origin in ("pretrained", "pretrained_head") or manifest.requires_pretrained_opt_in
        ):
            return (
                False,
                f"Strict own_weights profile refuses pretrained asset {asset_id} (origin={manifest.weight_origin}). "
                "Opt in explicitly with model_profile='pretrained'.",
                None,
            )
        if manifest.weight_filename is None:
            return True, "No external weight file required", None
        path = self.resolve_weight_path(manifest)
        if path is None or not path.is_file() or path.stat().st_size == 0:
            return (
                False,
                f"Missing weights for {asset_id} at {path}. Run `veritas provision` or configure local weights.",
                path,
            )
        if manifest.expected_sha256:
            actual = sha256_file(path)
            if actual.lower() != manifest.expected_sha256.lower():
                return (
                    False,
                    f"Corrupted weights for {asset_id}: sha256 mismatch (expected {manifest.expected_sha256[:12]}..., got {actual[:12]}...)",
                    path,
                )
        return True, "verified", path

    def is_eligible_for_own_target(self, asset_id: str) -> tuple[bool, str]:
        """Return True iff asset is verified, non-fixture, and trained from scratch under own_weights."""
        manifest = self._manifests.get(asset_id)
        if manifest is None:
            return False, f"Unregistered asset: {asset_id}"
        if manifest.is_fixture_model:
            return False, f"Fixture model {asset_id} is excluded from real benchmark targets."
        if manifest.weight_origin != "own_weights" or not manifest.counts_toward_own_target:
            return (
                False,
                f"Asset {asset_id} (origin={manifest.weight_origin}) does not count toward own-weights targets.",
            )
        ok, reason, _ = self.verify_asset(asset_id)
        return ok, reason

    def load(self, asset_id: str) -> tuple[Any | None, str]:
        with self._lock:
            if asset_id in self._loaded:
                return self._loaded[asset_id], "cached"
            manifest = self._manifests.get(asset_id)
            if manifest is None:
                return None, f"Unregistered asset: {asset_id}"
            ok, msg, path = self.verify_asset(asset_id)
            if not ok:
                self._load_errors[asset_id] = msg
                return None, msg
            loader = self._loaders.get(asset_id)
            if loader is None:
                msg = f"No loader registered for {asset_id}"
                self._load_errors[asset_id] = msg
                return None, msg
            if self._allocated_mb + manifest.estimated_memory_mb > self.memory_budget_mb:
                msg = (
                    f"Memory budget exceeded for {asset_id} "
                    f"({self._allocated_mb}+{manifest.estimated_memory_mb}MB > {self.memory_budget_mb}MB)"
                )
                self._load_errors[asset_id] = msg
                return None, msg
            try:
                obj = loader(manifest, path)
            except Exception as exc:
                msg = f"Load failed for {asset_id}: {type(exc).__name__}: {exc}"
                self._load_errors[asset_id] = msg
                return None, msg
            self._loaded[asset_id] = obj
            self._allocated_mb += manifest.estimated_memory_mb
            self._load_errors.pop(asset_id, None)
            return obj, "loaded"

    def get_active(self, task: str) -> tuple[AssetManifest | None, Any | None, str]:
        with self._lock:
            asset_id = self._active_by_task.get(task)
            if asset_id is None:
                return None, None, f"No asset registered for task {task}"
            manifest = self._manifests[asset_id]
        obj, msg = self.load(asset_id)
        return manifest, obj, msg

    def list_manifests(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for aid, m in sorted(self._manifests.items()):
                ok, reason, _ = self.verify_asset(aid)
                elig, elig_reason = self.is_eligible_for_own_target(aid)
                d = m.to_dict()
                d["available"] = ok
                d["availability_detail"] = reason
                d["active_for_task"] = self._active_by_task.get(m.task) == aid
                d["loaded"] = aid in self._loaded
                d["model_profile"] = self.model_profile
                d["eligible_for_own_target"] = elig
                d["eligibility_detail"] = elig_reason
                out.append(d)
            return out

    def save_catalog(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.list_manifests(), indent=2) + "\n", encoding="utf-8")

    def revisions(self) -> dict[str, str]:
        with self._lock:
            return {
                task: f"{aid}@{self._manifests[aid].revision}"
                for task, aid in sorted(self._active_by_task.items())
                if aid in self._manifests
            }
