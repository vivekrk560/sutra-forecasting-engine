"""Croston, SBA and TSB expected demand rates."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def intermittent_rate(
    history: ArrayLike,
    model: Literal["croston", "sba", "tsb"],
    *,
    alpha: float = 0.1,
    beta: float = 0.1,
) -> float:
    """Fit an intermittent-demand model and return its per-bucket forecast."""
    if model not in ("croston", "sba", "tsb"):
        raise ValueError("unknown intermittent model")
    if not (0 < alpha <= 1 and 0 < beta <= 1):
        raise ValueError("alpha and beta must be in (0, 1]")
    values = np.asarray(history, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("history must be a nonempty finite non-negative vector")
    events = np.flatnonzero(values)
    if not len(events):
        return 0.0
    if len(events) < 2:
        raise ValueError("intermittent model requires two positive observations")
    first = int(events[0])
    size = float(values[first])
    interval = float(first + 1)
    probability = 1.0 / interval
    last = first
    for index in range(first + 1, len(values)):
        value = float(values[index])
        occurred = value > 0
        if model == "tsb":
            probability = beta * occurred + (1 - beta) * probability
        if occurred:
            size = alpha * value + (1 - alpha) * size
            interval = alpha * (index - last) + (1 - alpha) * interval
            last = index
    if model == "tsb":
        return size * probability
    adjustment = 1 - alpha / 2 if model == "sba" else 1
    return adjustment * size / interval
