"""Validate and regularize canonical demand series."""

from dataclasses import dataclass
from datetime import date
from math import isfinite
from re import fullmatch

import pandas as pd

FREQUENCIES = ("D", "W-MON", "MS")


@dataclass(frozen=True)
class SeriesHistory:
    """Preserve the audit status of one input series."""

    series_id: str
    values: pd.Series
    issues: tuple[str, ...]
    imputed: int = 0


def _date(value: object) -> pd.Timestamp:
    if not isinstance(value, str) or not fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("expected YYYY-MM-DD")
    return pd.Timestamp(date.fromisoformat(value))


def prepare(
    data: pd.DataFrame,
    frequency: str = "MS",
    cutoff: str | None = None,
    *,
    fill_zero: bool = False,
) -> list[SeriesHistory]:
    """Validate input and retain an audit record for each identifiable series."""
    columns = ["series_id", "period", "actual"]
    if data.empty or not set(columns).issubset(data.columns) or not data.columns.is_unique:
        raise ValueError("Expected nonempty input with unique series_id, period and actual columns")
    if frequency not in FREQUENCIES:
        raise ValueError("frequency must be D, W-MON or MS")
    limit = _date(cutoff) if cutoff is not None else None
    offset = pd.tseries.frequencies.to_offset(frequency)
    if not data["series_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("series_id must contain nonempty strings")
    result = []
    for series_id, group in data.groupby("series_id", sort=True):
        issues: set[str] = set()
        rows: dict[pd.Timestamp, float] = {}
        for raw_period, raw_value in group[["period", "actual"]].itertuples(index=False, name=None):
            try:
                period = _date(raw_period)
            except (ValueError, OverflowError):
                issues.add("INVALID_DATE")
                continue
            if limit is not None and period > limit:
                continue
            if not offset.is_on_offset(period):
                issues.add("OFF_GRID")
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                issues.add("INVALID_ACTUAL")
                continue
            if not isfinite(value) or value < 0:
                issues.add("INVALID_ACTUAL")
            elif period in rows:
                issues.add("DUPLICATE_PERIOD")
            else:
                rows[period] = value
        values = pd.Series(rows, dtype=float).sort_index()
        imputed = 0
        if not issues and values.empty:
            issues.add("NO_HISTORY")
        if not issues:
            grid = pd.date_range(values.index[0], values.index[-1], freq=frequency)
            missing = len(grid) - len(values)
            if missing and not fill_zero:
                issues.add("MISSING_PERIODS")
            elif missing:
                values = values.reindex(grid, fill_value=0.0)
                imputed = missing
        result.append(SeriesHistory(str(series_id), values, tuple(sorted(issues)), imputed))
    return result
