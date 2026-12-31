"""Training weights that limit the influence of overrepresented image sources."""
from collections import Counter
from typing import Any


def source_weights(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Split mass by class, then source within class. Never read dev or test labels."""
    groups: dict[str, tuple[str, str]] = {}
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("Source balancing accepts training data only")
        label = row["label"]
        if label not in ("camera", "synthetic"):
            raise ValueError("Expected camera or synthetic")
        if row["id"] in groups:
            raise ValueError("Duplicate training ID")
        # 'source' can contain a per-file path. Do not use it as a dataset name.
        source = row.get("source_family") or row.get("dataset") or "unspecified"
        generator = row.get("generator") if label == "synthetic" else "camera"
        groups[row["id"]] = (label, f"{source}/{generator or 'unspecified'}")
    counts = Counter(groups.values())
    families = Counter(label for label, _ in counts)
    if len(families) != 2:
        raise ValueError("Both training classes are required")
    # Limit amplification of very small groups and keep average loss weight at one.
    weights = {
        key: min(4.0, len(rows) / (2 * families[group[0]] * counts[group]))
        for key, group in groups.items()
    }
    scale = len(rows) / sum(weights.values())
    return {key: value * scale for key, value in weights.items()}
