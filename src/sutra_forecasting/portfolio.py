"""Portfolio metrics on explicit forecast-decision support."""

from typing import Any

import pandas as pd

from .evaluation import scores

DECISIONS = ["series_id", "origin_date", "target_period", "horizon_index"]
COVERAGE = [
    "comparison_status",
    "forecasted_series_count",
    "eligible_series_count",
    "included_series_count",
    "excluded_series_count",
    "series_coverage",
    "reference_decision_count",
    "excluded_decision_count",
    "decision_coverage",
]


def _portfolio_row(
    scope: str,
    model: str,
    lead: int | None,
    sample: pd.DataFrame,
    eligible: pd.DataFrame,
    reference_count: int,
    forecasted_count: int,
    status: str,
) -> dict[str, Any]:
    included = int(sample["series_id"].nunique())
    return {
        "scope": scope,
        "model_id": model,
        "horizon_index": lead,
        "comparison_status": status,
        "forecasted_series_count": forecasted_count,
        "eligible_series_count": int(eligible["series_id"].nunique()),
        "included_series_count": included,
        "excluded_series_count": forecasted_count - included,
        "series_coverage": included / forecasted_count if forecasted_count else None,
        "reference_decision_count": reference_count,
        "excluded_decision_count": reference_count - len(sample),
        "decision_coverage": len(sample) / reference_count if reference_count else None,
        **scores(
            sample["actual"].to_numpy(dtype=float),
            sample["forecast"].to_numpy(dtype=float),
        ),
    }


def portfolio_metrics(
    predictions: pd.DataFrame,
    selection: pd.DataFrame,
    models: tuple[str, ...],
    horizon: int,
) -> list[dict[str, Any]]:
    """Report common and model-specific support without ranking across samples."""
    comparable = selection.loc[
        selection["eligibility"].eq("COMPARABLE")
        & selection["selection_stage"].eq("HISTORICAL_COMPARISON")
    ]
    standard = (
        predictions.iloc[:0]
        if comparable.empty
        else predictions.merge(
            comparable[["series_id", "model_id"]], on=["series_id", "model_id"]
        )
    )
    rows: list[dict[str, Any]] = []
    for group_keys in (
        ["series_id", "model_id"],
        ["series_id", "model_id", "horizon_index"],
    ):
        for key, group in standard.groupby(group_keys, sort=True):
            rows.append(
                {
                    "scope": "series",
                    "comparison_status": "COMPARABLE",
                    **dict(zip(group_keys, key, strict=True)),
                    **scores(group["actual"].to_numpy(), group["forecast"].to_numpy()),
                }
            )
    forecasted_count = int(
        selection.loc[selection["selected"].eq(True), "series_id"].nunique()
    )
    by_model = {model: standard.loc[standard["model_id"].eq(model)] for model in models}
    if len(models) < 2 or standard.empty:
        shared = standard.iloc[:0]
    else:
        counts = standard.groupby(DECISIONS, sort=False)["model_id"].nunique()
        shared_keys = counts.loc[counts.eq(len(models))].index.to_frame(index=False)
        shared = standard.merge(shared_keys, on=DECISIONS)
    selected = (
        standard
        if comparable.empty
        else standard.merge(
            comparable.loc[comparable["selected"].eq(True), ["series_id", "model_id"]],
            on=["series_id", "model_id"],
        )
    )
    for lead in (None, *range(1, horizon + 1)):
        reference = (
            standard
            if lead is None
            else standard.loc[standard["horizon_index"].eq(lead)]
        )
        reference_count = len(reference.drop_duplicates(DECISIONS))
        for model, available in by_model.items():
            eligible = (
                available
                if lead is None
                else available.loc[available["horizon_index"].eq(lead)]
            )
            common = shared.loc[shared["model_id"].eq(model)]
            if lead is not None:
                common = common.loc[common["horizon_index"].eq(lead)]
            rows.extend(
                (
                    _portfolio_row(
                        "panel_common",
                        model,
                        lead,
                        common,
                        eligible,
                        reference_count,
                        forecasted_count,
                        "COMPARABLE" if len(common) else "NOT_COMPARABLE",
                    ),
                    _portfolio_row(
                        "panel_model_specific",
                        model,
                        lead,
                        eligible,
                        eligible,
                        reference_count,
                        forecasted_count,
                        "DIAGNOSTIC" if len(eligible) else "NO_EVIDENCE",
                    ),
                )
            )
        chosen = (
            selected
            if lead is None
            else selected.loc[selected["horizon_index"].eq(lead)]
        )
        rows.append(
            _portfolio_row(
                "selected_panel",
                "selected",
                lead,
                chosen,
                chosen,
                reference_count,
                forecasted_count,
                "DIAGNOSTIC" if len(chosen) else "NO_EVIDENCE",
            )
        )
    return rows
