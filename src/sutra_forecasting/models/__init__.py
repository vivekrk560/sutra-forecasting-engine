"""Registered demand forecasters and fit diagnostics."""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast
from warnings import catch_warnings, simplefilter

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing

from ..evaluation import BASELINES, Vector, baseline
from ..intermittent import intermittent_rate

INTERMITTENT = ("croston", "sba", "tsb")
SMOOTHING = ("ses", "holt", "ets_additive")
MODELS = (*BASELINES, *SMOOTHING, *INTERMITTENT)


class FitError(ValueError):
    """A forecaster could not produce a usable fit or prediction."""


class BaseForecaster(Protocol):
    """Interface for per-origin model instances."""

    diagnostics: dict[str, Any]

    def is_eligible(self, history: Vector) -> tuple[bool, str]:
        """Return eligibility and its reason."""
        ...

    def fit(self, history: Vector) -> None:
        """Fit to the supplied training prefix."""
        ...

    def predict(self, horizon: int) -> Vector:
        """Predict the requested number of future buckets."""
        ...


@dataclass
class Forecaster:
    """Adapter for a model with explicit initialization and clipping policy."""

    model: str
    season: int
    window: int
    alpha: float
    beta: float
    diagnostics: dict[str, Any] = field(default_factory=dict, init=False)
    _history: Vector | None = field(default=None, init=False)
    _fit: Any = field(default=None, init=False)
    _rate: float | None = field(default=None, init=False)

    def is_eligible(self, history: Vector) -> tuple[bool, str]:
        """Check the smallest history on which this adapter can fit."""
        minimum = {
            "seasonal_naive": self.season,
            "trailing_mean": self.window,
            "ses": 2,
            "holt": 4,
            "ets_additive": 2 * self.season,
        }
        if self.model == "ets_additive" and self.season < 2:
            return False, "additive seasonality requires a period of at least two"
        if len(history) < minimum.get(self.model, 1):
            return False, "insufficient training periods"
        if self.model in INTERMITTENT and np.count_nonzero(history) < 2:
            return False, "fewer than two positive observations"
        return True, ""

    def fit(self, history: Vector) -> None:
        """Fit only to historical values supplied by the caller."""
        self._history, self._fit, self._rate = None, None, None
        self.diagnostics.clear()
        eligible, reason = self.is_eligible(history)
        if not eligible:
            raise FitError(reason)
        if not np.isfinite(history).all() or (history < 0).any():
            raise FitError("invalid training values")
        if not history.any():
            self._rate = 0.0
        elif self.model in INTERMITTENT:
            model = cast(Literal["croston", "sba", "tsb"], self.model)
            self._rate = intermittent_rate(
                history, model, alpha=self.alpha, beta=self.beta
            )
            self.diagnostics.update(alpha=self.alpha, beta=self.beta)
        elif self.model in SMOOTHING:
            with catch_warnings():
                simplefilter("error", ConvergenceWarning)
                try:
                    self._fit = self._fit_smoothing(history)
                except (
                    ValueError,
                    OverflowError,
                    ArithmeticError,
                    np.linalg.LinAlgError,
                    ConvergenceWarning,
                ) as error:
                    raise FitError(str(error)) from error
            self.diagnostics["converged"] = True
            self.diagnostics["parameters"] = {
                name: float(value)
                for name, value in self._fit.params.items()
                if isinstance(value, (float, int)) and np.isfinite(value)
            }
        self._history = history.copy()

    def _fit_smoothing(self, history: Vector) -> Any:
        if self.model == "ses":
            return SimpleExpSmoothing(history, initialization_method="estimated").fit(
                optimized=True,
                use_brute=False,
            )
        if self.model == "holt":
            return Holt(history, initialization_method="estimated").fit(
                optimized=True,
                use_brute=False,
            )
        return ExponentialSmoothing(
            history,
            trend="add",
            seasonal="add",
            seasonal_periods=self.season,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)

    def predict(self, horizon: int) -> Vector:
        """Return a finite nonnegative vector and record any clipping."""
        if type(horizon) is not int or horizon < 1:
            raise FitError("horizon must be a positive integer")
        if self._history is None:
            raise FitError("model has not been fitted")
        values: Vector
        if self._rate is not None:
            values = np.full(horizon, self._rate)
        elif self._fit is not None:
            values = np.asarray(self._fit.forecast(horizon), dtype=float)
        else:
            values = baseline(
                self.model, self._history, horizon, self.season, self.window
            )
        if values.shape != (horizon,) or not np.isfinite(values).all():
            raise FitError("invalid forecast shape or nonfinite prediction")
        self.diagnostics["clipped_count"] = int((values < 0).sum())
        return np.maximum(values, 0)


def forecaster(
    model: str, season: int, window: int, alpha: float, beta: float
) -> BaseForecaster:
    """Return a fresh instance for a known model ID."""
    if model not in MODELS:
        raise FitError(f"unknown model: {model}")
    return Forecaster(model, season, window, alpha, beta)
