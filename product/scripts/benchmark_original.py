"""Replay fixed, disjoint image evaluations with the original three FP32 checkpoints."""
from __future__ import annotations

import hashlib
import io
import json
import re
import statistics
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from veritas.models.image_consensus import consensus_margin, decision_margin

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def additional(root):
    used = records(root / "cifake_veritas_manifest.jsonl")
    if len(used) != 21000:
        raise ValueError("Expected the original 21,000-row manifest")
    parents = {row["source_group"].split("_")[-1] for row in used}
    seen = {row["hash"] for row in used}
    with zipfile.ZipFile(root / "raw/cifake/train.zip") as archive:
        # Reconstruct and exclude a previous 1,000-item diagnostic before sampling.
        for prefix, cap in [("VLite-20261231-", 500), ("Veritas-heldout-FP32-v1-", 1000)]:
            groups = [[], []]
            for name in sorted(archive.namelist(), key=lambda n: digest((prefix + n).encode())):
                match = re.fullmatch(r"(real|fake)/(\d+).*\.jpg", name)
                if not match or match[2] in parents:
                    continue
                label = int(match[1] == "fake")
                if len(groups[label]) >= cap:
                    continue
                data = archive.read(name)
                sha = digest(data)
                if sha in seen:
                    continue
                seen.add(sha)
                parents.add(match[2])
                groups[label].append((data, label))
                if all(len(g) == cap for g in groups):
                    break
            if any(len(g) != cap for g in groups):
                raise ValueError("Insufficient disjoint CIFAKE inputs")
    return [row for pair in zip(*groups) for row in pair]


def benchmark_rows(root, filename, split=None):
    for row in records(root / filename):
        if split and row["split"] != split:
            continue
        data = (root / row["rel_path"]).read_bytes()
        if digest(data) != row["sha256"] or row["label"] not in ("camera", "synthetic"):
            raise ValueError(f"Bad manifest record {row['id']}")
        yield data, int(row["label"] == "synthetic")


def evaluate(rows, models, baseline):
    counts = []
    times = [[], []]
    for idx, (data, label) in enumerate(rows):
        with Image.open(io.BytesIO(data)) as im:
            x = np.asarray(im.convert("RGB"))
        logits = {}
        # Alternate order to reduce systematic timing bias. Decode excluded for both.
        for key in (idx % 2, 1 - idx % 2):
            model = (baseline, models[43])[key]
            start = time.perf_counter()
            logits[key] = model.predict_logits(x)
            times[key].append((time.perf_counter() - start) * 1000)
        np.testing.assert_allclose(logits[0], logits[1], rtol=1e-4, atol=2e-4)
        margins = []
        for seed, model in models.items():
            values = logits[1] if seed == 43 else model.predict_logits(x)
            margins.append(decision_margin(*map(float, values), model.temperature, model.threshold))
        ref = decision_margin(*map(float, logits[0]), baseline.temperature, baseline.threshold)
        if (ref >= 0) != (margins[1] >= 0):
            raise RuntimeError(f"Fusion changed the decision on row {idx}")
        counts.append([label, *margins, consensus_margin(margins)])
    values = np.asarray(counts)
    y, p = values[:, 0].astype(bool), values[:, 1:] >= 0
    return dict(order=[17, 43, 89, "mean_margin"], n=len(y),
                accuracy=(p == y[:, None]).mean(0).tolist(),
                false_positives=p[~y].sum(0).tolist(), false_negatives=(~p[y]).sum(0).tolist(),
                median_ms_unfused_then_fused=[statistics.median(t[10:]) for t in times])


def main():
    import torch
    from veritas.models.image_forensics import load_image_detector

    torch.set_num_threads(2)
    root = ROOT / "datasets/image"
    paths = {s: ROOT / f".cache/image_runs/dw_rgb_fft_hp_s{s}/model.pt" for s in (17, 43, 89)}
    print(json.dumps({s: digest(p.read_bytes()) for s, p in paths.items()}))
    models = {s: load_image_detector(path, fuse_eval=True) for s, path in paths.items()}
    if any(model.is_fixture_model or model.calibration_status != "calibrated" for model in models.values()):
        raise ValueError("Expected calibrated real-data runs")
    original = load_image_detector(paths[43])
    for name, rows in [
        ("CIFAKE test", benchmark_rows(root, "cifake_benchmark_manifest.jsonl", "test")),
        ("CIFAKE additional", additional(root)),
        ("GenImage external", benchmark_rows(root, "genimage_external_manifest.jsonl")),
    ]:
        print(json.dumps({name: evaluate(rows, models, original)}), flush=True)


if __name__ == "__main__":
    main()
