"""Rolling-origin comparison and forecast orchestration."""

import json
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from .classification import classify
from .evaluation import Vector, scores
from .models import INTERMITTENT, FitError, forecaster
from .portfolio import COVERAGE, portfolio_metrics
from .schemas import ForecastConfig, ForecastResult
from .validation import audit, prepare

Row = dict[str, Any]
METRIC = [
    "count",
    "denominator",
    "absolute_error_sum",
    "signed_error_sum",
    "mae",
    "rmse",
    "wape",
    "bias",
]
PREDICTIONS = [
    "series_id",
    "model_id",
    "origin_date",
    "target_period",
    "horizon_index",
    "actual",
    "forecast",
    "absolute_error",
    "signed_error",
    "fit_status",
]
SELECTION = [
    "series_id",
    "model_id",
    "rank",
    "eligibility",
    "fold_count",
    "expected_folds",
    "failures",
    "selected",
    "selected_for_holdout",
    "selection_stage",
    "reason",
    "pattern",
    "fit_diagnostics",
] + METRIC
FORECASTS = [
    "series_id",
    "cutoff",
    "origin_date",
    "target_period",
    "horizon_index",
    "selected_model",
    "forecast",
    "forecast_status",
    "stale",
    "imputed",
    "clipped_count",
]
HOLDOUT = [
    "series_id",
    "model_id",
    "origin_date",
    "status",
] + METRIC
FAILURES = [
    "series_id",
    "model_id",
    "stage",
    "origin_date",
    "reason",
]
VALIDATION = [
    "series_id",
    "issue_code",
    "severity",
    "details",
    "count",
]
BACKTEST_METRICS = (
    [
        "scope",
        "series_id",
        "model_id",
        "horizon_index",
    ]
    + METRIC
    + COVERAGE
)


def _day(value: pd.Timestamp) -> str:
    return value.date().isoformat()


def _predict(model: str, values: Vector, config: ForecastConfig) -> tuple[Vector, Row]:
    if model == "zero":
        return np.zeros(config.horizon), {"clipped_count": 0}
    instance = forecaster(
        model, config.season, config.trailing_window, config.alpha, config.beta
    )
    instance.fit(values)
    return instance.predict(config.horizon), instance.diagnostics


def _record(
    key: str,
    model: str,
    dates: pd.DatetimeIndex,
    end: int,
    values: Vector,
    predicted: Vector,
) -> list[Row]:
    rows = []
    for lead, estimate in enumerate(predicted, 1):
        target = end + lead - 1
        actual = values[target]
        rows.append(
            {
                "series_id": key,
                "model_id": model,
                "origin_date": _day(dates[end - 1]),
                "target_period": _day(dates[target]),
                "horizon_index": lead,
                "actual": actual,
                "forecast": estimate,
                "absolute_error": abs(estimate - actual),
                "signed_error": estimate - actual,
                "fit_status": "OK",
            }
        )
    return rows


def _rank(rows: list[Row], config: ForecastConfig) -> list[Row]:
    preferred = {model: index for index, model in enumerate(config.preference)}
    comparable = [row for row in rows if row["eligibility"] == "COMPARABLE"]
    metric = "wape" if comparable and comparable[0]["wape"] is not None else "mae"
    ranked: list[Row] = []
    while comparable:
        best = min(row[metric] for row in comparable)
        tied = [row for row in comparable if row[metric] <= best + config.tie_tolerance]
        winner = min(
            tied,
            key=lambda row: (
                preferred.get(row["model_id"], len(preferred)),
                row["model_id"],
            ),
        )
        comparable.remove(winner)
        winner["rank"] = len(ranked) + 1
        ranked.append(winner)
    return ranked


def _compare(
    key: str,
    values: Vector,
    dates: pd.DatetimeIndex,
    ends: list[int],
    config: ForecastConfig,
    predictions: list[Row],
    failures: list[Row],
    *,
    stage: str = "BACKTEST",
) -> list[Row]:
    selection = []
    initial = values[: ends[0]] if ends else values[:0]
    pattern = classify(initial, min_periods=config.min_train)
    intermittent = pattern.label in ("INTERMITTENT", "LUMPY")
    for model in config.models:
        row: Row = {
            "series_id": key,
            "model_id": model,
            "fold_count": 0,
            "expected_folds": len(ends),
            "failures": 0,
            "selected": False,
            "selected_for_holdout": False,
            "pattern": pattern.label,
        }
        selection.append(row)
        instance = forecaster(
            model, config.season, config.trailing_window, config.alpha, config.beta
        )
        if (
            config.strategy == "demand_pattern"
            and model in INTERMITTENT
            and not intermittent
        ):
            row.update(
                eligibility="ROUTED_OUT",
                reason="initial prefix ADI does not indicate intermittent demand",
            )
            continue
        if not ends:
            row.update(eligibility="NOT_VALIDATED", reason="no complete folds")
            continue
        eligible, reason = instance.is_eligible(initial)
        if not eligible:
            row.update(eligibility="INELIGIBLE", reason=reason)
            continue
        local = []
        for end in ends:
            try:
                predicted, _ = _predict(model, values[:end], config)
            except (FitError, FloatingPointError, np.linalg.LinAlgError) as error:
                row["failures"] += 1
                failures.append(
                    {
                        "series_id": key,
                        "model_id": model,
                        "stage": stage,
                        "origin_date": _day(dates[end - 1]),
                        "reason": str(error),
                    }
                )
            else:
                row["fold_count"] += 1
                local.extend(_record(key, model, dates, end, values, predicted))
        predictions.extend(local)
        if row["failures"]:
            row.update(
                eligibility="FAILED_FOLD", reason="failed one or more required folds"
            )
        elif len(ends) < config.min_folds:
            row.update(
                eligibility="NOT_VALIDATED", reason="insufficient completed folds"
            )
        else:
            row.update(eligibility="COMPARABLE", reason="completed every required fold")
        if local:
            row.update(
                scores(
                    np.asarray([p["actual"] for p in local]),
                    np.asarray([p["forecast"] for p in local]),
                )
            )
    return selection


def forecast(data: pd.DataFrame, config: ForecastConfig) -> ForecastResult:
    """Compare models on complete folds, refit, and forecast by series."""
    mapping = {
        config.series_column: "series_id",
        config.period_column: "period",
        config.actual_column: "actual",
    }
    mapped = data[[name for name in mapping if name in data]].rename(columns=mapping)
    validation: list[dict[str, object]] = []
    selections: list[Row] = []
    predictions: list[Row] = []
    failures: list[Row] = []
    forecasts: list[Row] = []
    holdout: list[Row] = []
    production_selections: list[Row] = []
    for history in prepare(
        mapped,
        config.frequency,
        config.cutoff,
        fill_zero=config.gap_policy == "fill_zero",
    ):
        key = history.series_id
        validation.extend(audit(history))
        if history.issues:
            selections.append(
                {
                    "series_id": key,
                    "eligibility": "INVALID_GRID",
                    "reason": "|".join(history.issues),
                    "selected": False,
                }
            )
            if config.holdout:
                holdout.append({"series_id": key, "status": "NOT_AVAILABLE"})
            continue
        values = history.values.to_numpy()
        dates = pd.DatetimeIndex(history.values.index)
        length = len(values)
        holdout_end = length - config.horizon
        inner_ends = config.origins(holdout_end)
        reserve = config.holdout and len(inner_ends) >= config.min_folds
        ends = inner_ends if reserve else config.origins(length)
        selection_length = holdout_end if reserve else length
        if not values[:selection_length].any():
            rows: list[Row] = [
                {
                    "series_id": key,
                    "model_id": "zero",
                    "eligibility": "ALL_ZERO",
                    "reason": "no positive demand in selection history",
                    "selected": False,
                }
            ]
            ranked = rows
        else:
            rows = _compare(key, values, dates, ends, config, predictions, failures)
            ranked = _rank(rows, config)
        for row in rows:
            row["selection_stage"] = "HISTORICAL_COMPARISON"
        selections.extend(rows)
        restarted = False
        if config.holdout:
            result: Row = {"series_id": key, "status": "NOT_AVAILABLE"}
            if reserve and ranked:
                frozen = ranked[0]
                frozen["selected_for_holdout"] = True
                model = frozen["model_id"]
                result.update(model_id=model, origin_date=_day(dates[holdout_end - 1]))
                try:
                    predicted, _ = _predict(model, values[:holdout_end], config)
                except (FitError, FloatingPointError, np.linalg.LinAlgError) as error:
                    result["status"] = "FIT_FAILED"
                    failures.append(
                        {
                            "series_id": key,
                            "model_id": model,
                            "stage": "HOLDOUT",
                            "origin_date": result["origin_date"],
                            "reason": str(error),
                        }
                    )
                else:
                    result.update(scores(values[holdout_end:], predicted))
                    result["status"] = "OK"
            holdout.append(result)
            restarted = bool(
                result.get("status") == "OK"
                and result.get("model_id") == "zero"
                and values[holdout_end:].any()
            )
        if restarted:
            rows = _compare(
                key,
                values,
                dates,
                config.origins(length),
                config,
                [],
                failures,
                stage="PRODUCTION_RESELECTION",
            )
            for row in rows:
                row["selection_stage"] = "PRODUCTION_RESELECTION"
            ranked = _rank(rows, config)
            production_selections.extend(rows)
        final_origin = dates[-1]
        fallback: Row = {
            "series_id": key,
            "model_id": "naive",
            "eligibility": "NOT_VALIDATED",
            "reason": "naive fallback without comparable refit",
            "selection_stage": "PRODUCTION_RESELECTION"
            if restarted
            else "HISTORICAL_COMPARISON",
        }
        existing_naive = next((row for row in rows if row["model_id"] == "naive"), None)
        if not any(row["model_id"] == "naive" for row in ranked):
            ranked = [
                *ranked,
                existing_naive if existing_naive is not None else fallback,
            ]
        for row in ranked:
            model = row["model_id"]
            try:
                predicted, diagnostics = _predict(model, values, config)
            except (FitError, FloatingPointError, np.linalg.LinAlgError) as error:
                failures.append(
                    {
                        "series_id": key,
                        "model_id": model,
                        "stage": "REFIT",
                        "origin_date": _day(final_origin),
                        "reason": str(error),
                    }
                )
                row["reason"] += f"; refit failed: {error}"
                continue
            if row is fallback:
                (production_selections if restarted else selections).append(row)
            row["selected"] = True
            row["fit_diagnostics"] = json.dumps(
                diagnostics, sort_keys=True, allow_nan=False
            )
            status = "OK" if row["eligibility"] == "COMPARABLE" else "NOT_VALIDATED"
            if model == "zero":
                status = "ALL_ZERO"
            elif status == "NOT_VALIDATED":
                row["reason"] += "; selected naive fallback"
            if restarted:
                status = (
                    "RESELECTED_AFTER_HOLDOUT"
                    if status == "OK"
                    else "RESTART_NOT_VALIDATED"
                )
            offset = pd.tseries.frequencies.to_offset(config.frequency)
            assert offset is not None
            targets = pd.date_range(
                final_origin + offset, periods=config.horizon, freq=offset
            )
            for lead, (target, value) in enumerate(
                zip(targets, predicted, strict=True), 1
            ):
                forecasts.append(
                    {
                        "series_id": key,
                        "cutoff": config.cutoff,
                        "origin_date": _day(final_origin),
                        "target_period": _day(target),
                        "horizon_index": lead,
                        "selected_model": model,
                        "forecast": value,
                        "forecast_status": status,
                        "stale": history.stale,
                        "imputed": history.imputed,
                        "clipped_count": diagnostics["clipped_count"],
                    }
                )
            break
    prediction_table = pd.DataFrame(predictions, columns=PREDICTIONS)
    selection_table = pd.DataFrame(
        selections + production_selections, columns=SELECTION
    )
    selected = selection_table["selected"].eq(True)
    summary: dict[str, Any] = {
        "config": asdict(config),
        "series_count": int(selection_table["series_id"].nunique()),
        "forecasted_series": int(selected.sum()),
        "prediction_rows": len(predictions),
        "portfolio_comparison_models": config.models,
        "reselected_after_holdout": len(
            {row["series_id"] for row in production_selections}
        ),
        "fit_failure_count": len(failures),
        "stale_series": sum(row["issue_code"] == "STALE" for row in validation),
        "models_selected": selection_table.loc[selected, "model_id"]
        .value_counts()
        .to_dict(),
        "origin_start": min((row["origin_date"] for row in forecasts), default=None),
        "origin_end": max((row["origin_date"] for row in forecasts), default=None),
        "overlapping_targets": config.step is not None and config.step < config.horizon,
        "limitations": "Ranking folds are optimistic selection estimates. Holdout is reported separately.",
    }
    return ForecastResult(
        pd.DataFrame(forecasts, columns=FORECASTS),
        selection_table,
        prediction_table,
        pd.DataFrame(
            portfolio_metrics(
                prediction_table, selection_table, config.models, config.horizon
            ),
            columns=BACKTEST_METRICS,
        ),
        pd.DataFrame(holdout, columns=HOLDOUT),
        pd.DataFrame(validation, columns=VALIDATION),
        pd.DataFrame(failures, columns=FAILURES),
        summary,
    )
