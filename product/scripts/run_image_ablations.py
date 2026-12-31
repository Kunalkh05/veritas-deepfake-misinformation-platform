"""Controlled Image Forensic Ablation Suite (RGB, FFT, HP, SRM, SE, Patch-Pool).

Uses a deterministic, leakage-free subset of `multisource_manifest.jsonl` (CIFAKE + ADM + SD1.5)
for 5 epochs at 128x128 so each ablation runs in ~90s on Apple Silicon MPS, then evaluates on
dev, CIFAKE test, GenImage in-domain test, and unseen Wukong external.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from scripts.eval_image_v2 import _eval_rows
from veritas.models.image_forensics import load_image_detector
from veritas.training.train_image import train_one, load_manifest_rows


def build_ablation_manifest(src_manifest: Path, out_manifest: Path) -> Path:
    rows = load_manifest_rows(src_manifest)
    rng = random.Random(20261231)
    selected: list[dict[str, Any]] = []
    caps = {
        ("train", "cifake"): 2000,
        ("train", "genimage_adm"): 600,
        ("train", "genimage_sd15"): 520,
        ("dev", "cifake"): 1000,
        ("dev", "genimage_adm"): 100,
        ("dev", "genimage_sd15"): 80,
        ("calibration", "cifake"): 500,
        ("calibration", "genimage_adm"): 100,
        ("calibration", "genimage_sd15"): 80,
    }
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        sp = r["split"]
        sf = r.get("source_family", "cifake")
        if sp in ("test", "external"):
            selected.append(r)
        else:
            buckets.setdefault((sp, sf), []).append(r)
    for k, cap in caps.items():
        b = buckets.get(k, [])
        rng.shuffle(b)
        selected.extend(b[:cap])
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    return out_manifest


def main() -> int:
    data_root = Path("product/datasets/image")
    ab_manifest = build_ablation_manifest(
        data_root / "multisource_manifest.jsonl",
        Path("product/.cache/ablation_image_manifest.jsonl"),
    )
    ablations = [
        {"name": "1_rgb_only", "use_fft": False, "use_highpass": False, "use_srm": False, "use_se": True, "use_patch_pool": True},
        {"name": "2_rgb_fft", "use_fft": True, "use_highpass": False, "use_srm": False, "use_se": True, "use_patch_pool": True},
        {"name": "3_rgb_hp", "use_fft": False, "use_highpass": True, "use_srm": False, "use_se": True, "use_patch_pool": True},
        {"name": "4_rgb_srm", "use_fft": False, "use_highpass": False, "use_srm": True, "use_se": True, "use_patch_pool": True},
        {"name": "5_all_no_se_no_patch", "use_fft": True, "use_highpass": True, "use_srm": True, "use_se": False, "use_patch_pool": False},
        {"name": "6_full_multiscale_srm", "use_fft": True, "use_highpass": True, "use_srm": True, "use_se": True, "use_patch_pool": True},
    ]

    results = []
    for ab in ablations:
        cfg = {
            **ab,
            "arch": "multiscale_srm",
            "base_channels": 32,
            "dropout": 0.25,
            "input_size": 128,
            "lr": 0.002,
            "weight_decay": 0.0005,
            "label_smoothing": 0.03,
            "augment": True,
            "scale_jitter_prob": 0.35,
            "balance_sources": True,
        }
        out_dir = Path("product/.cache/image_ablations") / ab["name"]
        tr = train_one(
            manifest_path=ab_manifest,
            data_root=data_root,
            out_dir=out_dir,
            config=cfg,
            seed=17,
            epochs=5,
            patience=5,
            batch_size=32,
            use_lock=False,
        )
        det = load_image_detector(Path(tr["checkpoint_path"]), device="mps", fuse_eval=True)
        wukong_rows = [r for r in load_manifest_rows(ab_manifest) if r["split"] == "external"]
        ext = _eval_rows(det, wukong_rows, data_root, batch_size=64)
        row = {
            "name": ab["name"],
            "params": tr["model_stats"]["params"],
            "dev_acc": tr["dev_calibrated"]["accuracy"],
            "dev_auc": tr["dev_calibrated"]["roc_auc"],
            "wukong_ext_acc": ext["accuracy"],
            "wukong_ext_bal_acc": ext["balanced_accuracy"],
            "wukong_ext_auc": ext["roc_auc"],
        }
        results.append(row)
        print("ABLATION:", json.dumps(row), flush=True)

    out_p = Path("product/reports/image_ablations.json")
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
