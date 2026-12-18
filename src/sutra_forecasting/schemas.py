"""Public forecasting configuration and result types."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .config import RunConfig
from .models import MODELS


@dataclass(frozen=True)
class ForecastConfig(RunConfig):
    """Configure model comparison, demand routing and final holdout."""

    models: tuple[str, ...] = MODELS
    strategy: str = "all_eligible"
    alpha: float = 0.1
    beta: float = 0.1
    holdout: bool = False
    tie_tolerance: float = 1e-10
    preference: tuple[str, ...] = MODELS

    def __post_init__(self) -> None:
        super().__post_init__()
        from math import isfinite

        if not self.models or any(model not in MODELS for model in self.models):
            raise ValueError("models must contain registered model IDs")
        for name in ("models", "preference"):
            values = tuple(getattr(self, name))
            if len(set(values)) != len(values) or any(
                model not in MODELS for model in values
            ):
                raise ValueError(f"{name} must contain unique registered model IDs")
            object.__setattr__(self, name, values)
        if self.strategy not in ("all_eligible", "demand_pattern"):
            raise ValueError("unknown model selection strategy")
        if not (0 < self.alpha <= 1 and 0 < self.beta <= 1):
            raise ValueError("alpha and beta must be in (0, 1]")
        if not isfinite(self.tie_tolerance) or self.tie_tolerance < 0:
            raise ValueError("tie_tolerance must be finite and nonnegative")
        if type(self.holdout) is not bool:
            raise ValueError("holdout must be boolean")


@dataclass(frozen=True)
class ForecastResult:
    """Forecasts, comparison scores, holdout evidence and operational audit."""

    forecasts: pd.DataFrame
    model_selection: pd.DataFrame
    backtest_predictions: pd.DataFrame
    backtest_metrics: pd.DataFrame
    holdout_metrics: pd.DataFrame
    validation: pd.DataFrame
    model_failures: pd.DataFrame
    summary: dict[str, Any]
