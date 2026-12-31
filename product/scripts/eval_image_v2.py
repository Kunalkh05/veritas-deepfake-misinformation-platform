"""Evaluate an image checkpoint across CIFAKE test, GenImage test, unseen Wukong external, and historical GenImage external."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from veritas.models.image_forensics import load_image_detector
from veritas.training.train_image import (
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    RealImageDataset,
    load_manifest_rows,
    peak_rss_mb,
)


def _eval_rows(
    detector: Any,
    rows: list[dict[str, Any]],
    data_root: Path,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    use_fft = bool(getattr(detector.model, "use_fft", True))
    use_hp = bool(getattr(detector.model, "use_highpass", True))
    ds = RealImageDataset(
        rows,
        data_root,
        input_size=detector.input_size,
        use_fft=use_fft,
        use_highpass=use_hp,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs_all, y_all = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            logits = detector.model(
                batch["rgb"].to(detector.device),
                batch["fft"].to(detector.device),
                batch["hp"].to(detector.device),
            )
            scaled = logits / max(1e-3, detector.temperature)
            p = torch.softmax(scaled, dim=-1)[:, 1].cpu().numpy()
            probs_all.append(p)
            y_all.append(batch["label"].numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.concatenate(probs_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    pred = (probs >= detector.threshold).astype(np.int64)

    acc = float((pred == y).mean())
    bal = float(balanced_accuracy_score(y, pred)) if len(set(y.tolist())) > 1 else acc
    prec = float(precision_score(y, pred, zero_division=0))
    rec = float(recall_score(y, pred, zero_division=0))
    f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    auc = float(roc_auc_score(y, probs)) if len(set(y.tolist())) > 1 else None
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)

    by_gen: dict[str, dict[str, Any]] = {}
    gens = [r.get("generator") or r.get("source_family") or "unknown" for r in rows]
    for g in sorted(set(gens)):
        mask = np.array([x == g for x in gens])
        by_gen[g] = {
            "n": int(mask.sum()),
            "acc": round(float((pred[mask] == y[mask]).mean()), 4),
        }

    return {
        "n": int(len(y)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "macro_f1": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "ms_per_image": round(elapsed_ms / max(1, len(y)), 3),
        "by_generator": by_gen,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("product/datasets/image"))
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    det = load_image_detector(args.checkpoint, device=args.device, fuse_eval=True)
    ms_rows = load_manifest_rows(args.data_root / "multisource_manifest.jsonl")
    cifake_test = [r for r in ms_rows if r["split"] == "test" and r.get("source_family") == "cifake"]
    gen_test = [r for r in ms_rows if r["split"] == "test" and r.get("source_family") != "cifake"]
    wukong_ext = [r for r in ms_rows if r["split"] == "external"]
    hist_ext = load_manifest_rows(args.data_root / "genimage_external_manifest.jsonl")

    res = {
        "checkpoint": str(args.checkpoint),
        "size_bytes": args.checkpoint.stat().st_size,
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "cifake_test": _eval_rows(det, cifake_test, args.data_root),
        "genimage_indomain_test": _eval_rows(det, gen_test, args.data_root),
        "wukong_unseen_external": _eval_rows(det, wukong_ext, args.data_root),
        "historical_genimage_external": _eval_rows(det, hist_ext, args.data_root),
    }
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
