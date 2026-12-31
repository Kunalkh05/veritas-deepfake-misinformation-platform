"""Universal Image Forensics (Ojha et al. S20): Frozen DINOv2/CLIP + SRM/FFT Probe.

Extracts frozen embeddings once on MPS (cached to .npz), trains a lightweight linear/MLP
probe with source-balanced loss and calibration, and evaluates cross-generator
generalization on unseen generators (Wukong, SD1.5, ADM, CIFAKE).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from transformers import AutoImageProcessor, AutoModel

from veritas.training.image_balance import source_weights
from veritas.training.metrics import temperature_scale
from veritas.training.train_image import LABEL_TO_IDX, load_manifest_rows


def extract_frozen_embeddings(
    rows: list[dict[str, Any]],
    data_root: Path,
    cache_path: Path,
    *,
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 64,
) -> np.ndarray:
    if cache_path.exists():
        d = np.load(cache_path)
        if int(d["n_rows"]) == len(rows) and str(d["model_name"][0]) == model_name:
            return d["embeddings"]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    embs: list[np.ndarray] = []
    t0 = time.perf_counter()
    print(f"Extracting {model_name} embeddings for {len(rows)} images on {device}...", flush=True)
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            imgs = []
            for r in batch_rows:
                p = data_root / r["rel_path"]
                with Image.open(p) as im:
                    imgs.append(ImageOps.exif_transpose(im).convert("RGB"))
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            out = model(**inputs)
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                vec = out.pooler_output
            else:
                vec = out.last_hidden_state[:, 0, :]
            vec = nn.functional.normalize(vec.float(), p=2, dim=-1)
            embs.append(vec.cpu().numpy())
            if (start // batch_size) % 50 == 0:
                print(f"  extracted {min(start + batch_size, len(rows))}/{len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if device == "mps":
        torch.mps.empty_cache()

    all_embs = np.concatenate(embs, axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        n_rows=np.array([len(rows)], dtype=np.int64),
        model_name=np.array([model_name]),
        embeddings=all_embs,
    )
    print(f"Cached {all_embs.shape} embeddings to {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return all_embs


def eval_subset(
    probs_pos: np.ndarray,
    y: np.ndarray,
    rows: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    if len(y) == 0:
        return {"n": 0}
    pred = (probs_pos >= threshold).astype(np.int64)
    acc = float((pred == y).mean())
    bal = float(balanced_accuracy_score(y, pred)) if len(set(y.tolist())) > 1 else acc
    f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    auc = float(roc_auc_score(y, probs_pos)) if len(set(y.tolist())) > 1 else None
    by_gen: dict[str, dict[str, Any]] = {}
    gens = [r.get("generator") or r.get("source_family") or "unknown" for r in rows]
    for g in sorted(set(gens)):
        m = np.array([x == g for x in gens])
        by_gen[g] = {"n": int(m.sum()), "acc": round(float((pred[m] == y[m]).mean()), 4)}
    return {
        "n": int(len(y)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal, 4),
        "macro_f1": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "by_generator": by_gen,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("product/datasets/image"))
    p.add_argument("--model-name", type=str, default="facebook/dinov2-small")
    p.add_argument("--cache-path", type=Path, default=Path("product/.cache/image_dinov2_small.npz"))
    p.add_argument("--out-json", type=Path, default=Path("product/reports/image_universal_dinov2.json"))
    args = p.parse_args()

    ms_rows = load_manifest_rows(args.data_root / "multisource_manifest.jsonl")
    hist_rows = load_manifest_rows(args.data_root / "genimage_external_manifest.jsonl")
    all_rows = ms_rows + hist_rows
    embs = extract_frozen_embeddings(all_rows, args.data_root, args.cache_path, model_name=args.model_name)

    ms_embs = embs[: len(ms_rows)]
    hist_embs = embs[len(ms_rows) :]

    tr_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "train"]
    dv_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "dev"]
    ca_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "calibration"]
    te_cf_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "test" and r.get("source_family") == "cifake"]
    te_gi_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "test" and r.get("source_family") != "cifake"]
    ext_wk_idx = [i for i, r in enumerate(ms_rows) if r["split"] == "external"]

    y_ms = np.array([LABEL_TO_IDX[r["label"]] for r in ms_rows], dtype=np.int64)
    y_hist = np.array([LABEL_TO_IDX[r["label"]] for r in hist_rows], dtype=np.int64)

    tr_rows = [ms_rows[i] for i in tr_idx]
    sw = source_weights(tr_rows)
    sample_w = np.array([sw[r["id"]] for r in tr_rows], dtype=np.float64)

    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(ms_embs[tr_idx], y_ms[tr_idx], sample_weight=sample_w)

    # Tune threshold on dev
    dv_probs = clf.predict_proba(ms_embs[dv_idx])[:, 1]
    best_th, best_acc = 0.5, -1.0
    for th in np.linspace(0.2, 0.8, 61):
        a = float(((dv_probs >= th).astype(int) == y_ms[dv_idx]).mean())
        if a > best_acc:
            best_acc, best_th = a, float(th)

    res = {
        "model_name": args.model_name,
        "threshold_dev": round(best_th, 3),
        "dev": eval_subset(dv_probs, y_ms[dv_idx], [ms_rows[i] for i in dv_idx], best_th),
        "cifake_test": eval_subset(clf.predict_proba(ms_embs[te_cf_idx])[:, 1], y_ms[te_cf_idx], [ms_rows[i] for i in te_cf_idx], best_th),
        "genimage_indomain_test": eval_subset(clf.predict_proba(ms_embs[te_gi_idx])[:, 1], y_ms[te_gi_idx], [ms_rows[i] for i in te_gi_idx], best_th),
        "wukong_unseen_external": eval_subset(clf.predict_proba(ms_embs[ext_wk_idx])[:, 1], y_ms[ext_wk_idx], [ms_rows[i] for i in ext_wk_idx], best_th),
        "historical_genimage_external": eval_subset(clf.predict_proba(hist_embs)[:, 1], y_hist, hist_rows, best_th),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
