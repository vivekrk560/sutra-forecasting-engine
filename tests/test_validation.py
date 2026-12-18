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


def test_invalid_values_and_calendar():
    data = pd.DataFrame(
        [
            ("bad_date", "2026-01-01T00:00:00Z", 4),
            ("bad_number", "2026-01-05", "missing"),
            ("infinity", "2026-01-05", float("inf")),
            ("negative", "2026-01-05", -1),
            ("valid", "2026-01-05", 0),
            ("wrong_day", "2026-01-06", 1),
            ("future_only", "2026-02-02", 1),
        ],
        columns=["series_id", "period", "actual"],
    )
    histories = {row.series_id: row for row in prepare(data, "W-MON", "2026-01-12")}
    assert histories["bad_date"].issues == ("INVALID_DATE",)
    for name in ("bad_number", "infinity", "negative"):
        assert histories[name].issues == ("INVALID_ACTUAL",)
    assert histories["wrong_day"].issues == ("OFF_GRID",)
    assert histories["future_only"].issues == ("NO_HISTORY",)
    assert histories["valid"].stale
    assert not prepare(data[data.series_id == "wrong_day"], "D")[0].issues


def test_schema_and_frequency():
    for data, frequency in (
        (pd.DataFrame(), "MS"),
        (
            pd.DataFrame(
                {"series_id": [None], "period": ["2025-01-01"], "actual": [1]}
            ),
            "MS",
        ),
        (
            pd.DataFrame({"series_id": ["1"], "period": ["2025-01-01"], "actual": [1]}),
            "Q",
        ),
    ):
        try:
            prepare(data, frequency)
        except ValueError:
            pass
        else:
            raise AssertionError("expected validation failure")
