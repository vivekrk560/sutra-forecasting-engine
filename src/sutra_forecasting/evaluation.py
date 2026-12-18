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


def finite_metric(value: float) -> float:
    """Reject a derived metric that cannot be represented as a finite float."""
    if not np.isfinite(value):
        raise ValueError("derived metric exceeds the finite floating-point range")
    return value


def scores(actual: Vector, forecast: Vector) -> dict[str, float | int | None]:
    """Compute pooled errors from equal-length finite nonnegative vectors."""
    if actual.ndim != 1 or forecast.ndim != 1 or actual.shape != forecast.shape:
        raise ValueError(
            "actual and forecast must be equal-length one-dimensional vectors"
        )
    if not np.isfinite(actual).all() or not np.isfinite(forecast).all():
        raise ValueError("actual and forecast must be finite")
    if (actual < 0).any() or (forecast < 0).any():
        raise ValueError("actual and forecast must be nonnegative")
    errors = forecast - actual
    magnitudes = np.abs(errors)
    with np.errstate(over="ignore", invalid="ignore"):
        denominator = finite_metric(float(actual.sum()))
        absolute = finite_metric(float(magnitudes.sum()))
        signed = finite_metric(float(errors.sum()))
    count = len(actual)
    scale = float(magnitudes.max(initial=0))
    rmse = scale * float(np.sqrt(np.mean((errors / scale) ** 2))) if scale else 0.0
    return {
        "count": count,
        "denominator": denominator,
        "absolute_error_sum": absolute,
        "signed_error_sum": signed,
        "mae": absolute / count if count else None,
        "rmse": rmse if count else None,
        "wape": finite_metric(absolute / denominator) if denominator else None,
        "bias": finite_metric(signed / denominator) if denominator else None,
    }
