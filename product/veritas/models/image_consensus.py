"""Decision rule shared by local inference and paired evaluation."""
from __future__ import annotations

import math
from collections.abc import Sequence


def consensus_margin(margins: Sequence[float]) -> float:
    """Average binary decision margins. No early exit or confidence gating."""
    if not margins or not all(math.isfinite(v) for v in margins):
        raise ValueError("Expected finite, nonempty image margins")
    return math.fsum(margins) / len(margins)


def decision_margin(real: float, synthetic: float, temperature: float, threshold: float) -> float:
    """Zero is the member's own operating point after temperature scaling."""
    if not 0 < threshold < 1 or not (math.isfinite(temperature) and temperature > 0):
        raise ValueError("Invalid binary threshold or temperature")
    return (synthetic - real) / temperature - math.log(threshold / (1 - threshold))
