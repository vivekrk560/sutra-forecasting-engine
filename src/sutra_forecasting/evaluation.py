"""Chronological baseline methods and pooled demand error metrics."""

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
BASELINES = ("naive", "seasonal_naive", "trailing_mean")


def baseline(
    model: str, history: Vector, horizon: int, season: int, window: int
) -> Vector:
    """Return a baseline forecast using the supplied training prefix."""
    if model == "naive":
        return np.full(horizon, history[-1])
    if model == "seasonal_naive":
        return np.resize(history[-season:], horizon)
    if model == "trailing_mean":
        return np.full(horizon, history[-window:].mean())
    raise ValueError(f"unknown baseline: {model}")


def scores(actual: Vector, forecast: Vector) -> dict[str, float | int | None]:
    """Compute pooled errors and retain the denominator and sample count."""
    errors = forecast - actual
    denominator = float(actual.sum())
    absolute = float(np.abs(errors).sum())
    signed = float(errors.sum())
    return {
        "count": len(actual),
        "denominator": denominator,
        "absolute_error_sum": absolute,
        "signed_error_sum": signed,
        "mae": absolute / len(actual) if len(actual) else None,
        "rmse": float(np.sqrt(np.mean(errors**2))) if len(actual) else None,
        "wape": absolute / denominator if denominator else None,
        "bias": signed / denominator if denominator else None,
    }
