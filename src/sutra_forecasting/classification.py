"""Demand pattern classification for regular non-negative series."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class DemandPattern:
    """Classification label and the statistics used to assign it."""

    label: str
    adi: float | None = None
    cv_squared: float | None = None


def classify(
    history: ArrayLike,
    *,
    min_periods: int = 12,
    adi_threshold: float = 1.32,
    cv_squared_threshold: float = 0.49,
) -> DemandPattern:
    """Classify a regular series using ADI and positive-demand population CV²."""
    values = np.asarray(history, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("history must be a finite non-negative vector")
    if min_periods < 1 or not np.isfinite([adi_threshold, cv_squared_threshold]).all():
        raise ValueError("invalid classification thresholds")
    if adi_threshold <= 0 or cv_squared_threshold < 0:
        raise ValueError("invalid classification thresholds")
    if len(values) < min_periods:
        return DemandPattern("INSUFFICIENT_HISTORY")
    positive = values[values > 0]
    if len(positive) == 0:
        return DemandPattern("ALL_ZERO")
    if len(positive) == 1:
        return DemandPattern("INSUFFICIENT_HISTORY")
    adi = len(values) / len(positive)
    scaled = positive / positive.max()
    cv_squared = float((scaled.std() / scaled.mean()) ** 2)
    if adi <= adi_threshold:
        label = "SMOOTH" if cv_squared <= cv_squared_threshold else "ERRATIC"
    else:
        label = "INTERMITTENT" if cv_squared <= cv_squared_threshold else "LUMPY"
    return DemandPattern(label, adi, cv_squared)
