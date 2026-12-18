import numpy as np
import pandas as pd

from sutra_forecasting import ForecastConfig, forecast
from sutra_forecasting.evaluation import baseline, scores
from sutra_forecasting.models import FitError, forecaster


def panel(values, key="001"):
    dates = pd.date_range("2023-01-01", periods=len(values), freq="MS")
    return pd.DataFrame(
        {"series_id": key, "period": dates.strftime("%Y-%m-%d"), "actual": values}
    )


def test_baselines_and_scores():
    values = np.arange(1.0, 7.0)
    assert baseline("naive", values[:3], 2, 3, 3).tolist() == [3, 3]
    assert baseline("seasonal_naive", values, 5, 3, 3).tolist() == [4, 5, 6, 4, 5]
    assert baseline("trailing_mean", values, 2, 3, 3).tolist() == [5, 5]
    metric = scores(np.array([10.0, 20.0]), np.array([8.0, 25.0]))
    assert metric["wape"] == 7 / 30
    assert metric["bias"] == 3 / 30
    assert metric["mae"] == 3.5
    zero = scores(np.zeros(2), np.ones(2))
    assert zero["wape"] is None and zero["bias"] is None and zero["mae"] == 1.0


def test_smoothing_smoke():
    for model, values in (
        ("ses", np.ones(12)),
        ("holt", np.arange(1.0, 13.0)),
        ("ets_additive", np.tile([1.0, 4.0, 2.0], 8)),
    ):
        instance = forecaster(model, 3, 3, 0.1, 0.1)
        assert instance.is_eligible(values)[0]
        instance.fit(values)
        estimates = instance.predict(5)
        assert estimates.shape == (5,)
        assert np.isfinite(estimates).all() and (estimates >= 0).all()
        assert instance.diagnostics["converged"]


def test_holdout_selection_and_earlier_predictions_are_frozen():
    data = panel([1, 8, 2] * 12)
    config = ForecastConfig(
        models=("naive", "seasonal_naive"),
        seasonal_period=3,
        min_train=6,
        horizon=3,
        holdout=True,
    )
    first = forecast(data, config)
    data.loc[33:, "actual"] = 500
    altered = forecast(data, config)
    assert first.holdout_metrics.iloc[0].model_id == "seasonal_naive"
    assert altered.holdout_metrics.iloc[0].model_id == "seasonal_naive"
    assert altered.holdout_metrics.iloc[0].wape > first.holdout_metrics.iloc[0].wape
    pd.testing.assert_frame_equal(
        first.backtest_predictions, altered.backtest_predictions
    )
    assert set(first.backtest_metrics.scope) == {"series", "panel", "selected_panel"}
    assert first.forecasts.forecast.tolist() == [1, 8, 2]
    assert altered.forecasts.forecast.tolist() == [500, 500, 500]


def test_strict_gaps_imputation_cutoff_stale_and_zero():
    gapped = panel([2, 4, 6, 100]).drop(index=1)
    data = pd.concat([gapped, panel([0, 0, 0], "002"), panel([7], "003")])
    strict = forecast(data, ForecastConfig(models=("naive",), cutoff="2023-06-01"))
    assert set(strict.forecasts.series_id) == {"002", "003"}
    assert set(strict.forecasts.forecast_status) == {"ALL_ZERO", "NOT_VALIDATED"}
    assert "MISSING_PERIODS" in set(strict.validation.issue_code)
    filled = forecast(
        data,
        ForecastConfig(models=("naive",), cutoff="2023-03-01", gap_policy="fill_zero"),
    )
    row = filled.forecasts[filled.forecasts.series_id.eq("001")].iloc[0]
    assert row.forecast == 6 and row.imputed == 1 and row.target_period == "2023-04-01"
    stale = filled.forecasts[filled.forecasts.series_id.eq("003")].iloc[0]
    assert stale.stale and stale.target_period == "2023-02-01"
    assert {"AFTER_CUTOFF", "IMPUTED_ZERO", "STALE"} <= set(
        filled.validation.issue_code
    )


def test_routing_ties_and_failure():
    data = panel([5] * 18)
    config = ForecastConfig(
        models=("trailing_mean", "naive", "croston"),
        min_train=4,
        preference=("naive",),
        strategy="demand_pattern",
        max_folds=4,
    )
    result = forecast(data, config)
    assert result.forecasts.iloc[0].selected_model == "naive"
    assert (
        result.model_selection.set_index("model_id").loc["croston", "eligibility"]
        == "ROUTED_OUT"
    )
    assert result.model_selection["fold_count"].max() == 4
    from sutra_forecasting import engine

    original = engine._predict

    def fail(model, values, active_config):
        if model == "trailing_mean" and len(values) in (4, 18):
            raise FitError("injected failure")
        return original(model, values, active_config)

    engine._predict = fail
    try:
        failed = forecast(
            data, ForecastConfig(models=("trailing_mean", "naive"), min_train=4)
        )
    finally:
        engine._predict = original
    assert set(failed.model_failures.stage) == {"BACKTEST"}
    assert failed.forecasts.iloc[0].selected_model == "naive"
    assert (
        failed.model_selection.set_index("model_id").loc["trailing_mean", "eligibility"]
        == "FAILED_FOLD"
    )


def test_invalid_series_and_config():
    result = forecast(panel([1, -1]), ForecastConfig(holdout=True))
    assert result.forecasts.empty
    assert result.holdout_metrics.iloc[0].status == "NOT_AVAILABLE"
    for option in (
        {"alpha": 0},
        {"models": ("bad",)},
        {"strategy": "bad"},
        {"horizon": False},
        {"holdout": 1},
        {"tie_tolerance": -1},
        {"preference": ("naive", "naive")},
    ):
        try:
            ForecastConfig(**option)
        except ValueError:
            pass
        else:
            raise AssertionError(option)


def test_refit_failure_and_frozen_zero():
    from sutra_forecasting import engine

    data = panel([5] * 18)
    original = engine._predict

    def fail(model, values, config):
        if model == "naive" and len(values) == 18:
            raise FitError("refit-only failure")
        return original(model, values, config)

    engine._predict = fail
    try:
        result = forecast(
            data, ForecastConfig(models=("naive", "trailing_mean"), min_train=4)
        )
    finally:
        engine._predict = original
    assert result.forecasts.iloc[0].selected_model == "trailing_mean"
    assert result.model_failures.iloc[0].stage == "REFIT"
    zero = forecast(
        panel([0] * 15 + [8, 9, 10]),
        ForecastConfig(horizon=3, min_train=3, holdout=True),
    )
    assert zero.holdout_metrics.iloc[0].model_id == "zero"
    assert zero.forecasts.iloc[0].forecast_status == "FROZEN_ZERO_BASELINE"
    assert zero.holdout_metrics.iloc[0].wape == 1.0


def test_forecast_adapter_rejects_invalid_operations():
    instance = forecaster("croston", 3, 3, 0.1, 0.1)
    for operation in (
        lambda: forecaster("not-a-model", 3, 3, 0.1, 0.1),
        lambda: instance.predict(2),
        lambda: instance.predict(0),
        lambda: instance.fit(np.array([0.0, 1.0])),
    ):
        try:
            operation()
        except FitError:
            pass
        else:
            raise AssertionError("invalid operation must fail")
    instance.fit(np.array([0.0, 10.0, 0.0, 20.0]))
    fitted = instance.predict(3)
    assert fitted.shape == (3,)
    assert fitted[0] == fitted[2]
