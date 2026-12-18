import pandas as pd

from sutra_forecasting.validation import prepare


def test_cutoff_and_missing_period_policy():
    data = pd.DataFrame(
        [("001", "2026-03-01", 3), ("001", "2026-01-01", 1), ("001", "2026-04-01", 9)],
        columns=["series_id", "period", "actual"],
    )
    assert prepare(data)[0].issues == ("MISSING_PERIODS",)
    history = prepare(data, cutoff="2026-03-01", fill_zero=True)[0]
    assert history.series_id == "001"
    assert history.imputed == 1
    assert history.values.tolist() == [1, 0, 3]


def test_duplicate_and_off_grid():
    data = pd.DataFrame(
        [("a", "2026-01-01", 1), ("a", "2026-01-01", 2), ("b", "2026-01-02", 3)],
        columns=["series_id", "period", "actual"],
    )
    assert [item.issues for item in prepare(data)] == [
        ("DUPLICATE_PERIOD",),
        ("OFF_GRID",),
    ]
