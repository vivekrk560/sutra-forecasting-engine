"""Regression reproductions from the shared technical review."""

import csv
import json

import numpy as np
import pandas as pd
import pytest

from sutra_forecasting import ForecastConfig, forecast
from sutra_forecasting.cli import main
from sutra_forecasting.evaluation import scores
from sutra_forecasting.validation import MAX_ACTUAL


@pytest.mark.parametrize("mapped", [False, True])
def test_h01_duplicate_headers_rejected_before_pandas(tmp_path, capsys, mapped):
    source = tmp_path / "input.csv"
    config = tmp_path / "config.json"
    names = ("Item, ID", "Date", "Qty") if mapped else ("series_id", "period", "actual")
    config.write_text(
        json.dumps(
            dict(
                zip(
                    ("series_column", "period_column", "actual_column"),
                    names,
                    strict=True,
                )
            )
        )
    )
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*names, names[-1]])
        writer.writerow(["001", "2024-01-01", 1, 999])
    target = tmp_path / "reports"
    args = [
        "run",
        "--input",
        str(source),
        "--output-dir",
        str(target),
        "--config",
        str(config),
    ]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert "duplicate CSV header names" in capsys.readouterr().err
    assert not target.exists()
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(names)
        writer.writerow(["001", "2024-01-01", 1])
    assert main(args) == 0
    path = target / "forecasts.csv"
    with path.open(newline="") as stream:
        assert next(csv.DictReader(stream))["series_id"] == "001"


def test_h02_spreadsheet_export_neutralizes_text_and_keeps_default_keys(tmp_path):
    ids = ["=1+1", "\t001", "\r0", "  +10", "\uff1d2", "001", 'a,"quote"']
    source = tmp_path / "input.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(["series_id", "period", "actual"])
        writer.writerows((key, "2024-01-01", 1) for key in ids)
    csv_name = "forecasts.csv"
    for mode in ("canonical", "spreadsheet"):
        output = tmp_path / mode
        args = [
            "run",
            "--input",
            str(source),
            "--output-dir",
            str(output),
            "--horizon",
            "1",
        ]
        if mode == "spreadsheet":
            args.append("--spreadsheet-safe")
        assert main(args) == 0
        with (output / csv_name).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = (
            ids
            if mode == "canonical"
            else [f"text: {key}" for key in ids[:5]] + ids[5:]
        )
        assert sorted(row["series_id"] for row in rows) == sorted(expected)


def test_h03_scores_check_shape_and_float_range():
    with pytest.raises(ValueError, match="equal-length"):
        scores(np.ones((2, 1)), np.ones(2))
    with pytest.raises(ValueError, match="equal-length"):
        scores(np.ones(1), np.ones(2))
    with pytest.raises(ValueError, match="finite floating-point range"):
        scores(np.array([1e308, 1e308]), np.array([5e307, 5e307]))
    with pytest.raises(ValueError, match="finite floating-point range"):
        scores(np.array([1e-300]), np.array([1e300]))
    assert scores(np.array([0.0]), np.array([1e300]))["rmse"] == 1e300
    assert scores(np.array([0.0]), np.array([1e300]))["wape"] is None
    near = scores(np.full(2, MAX_ACTUAL), np.full(2, MAX_ACTUAL / 2))
    assert near["wape"] == 0.5
    assert near["bias"] == -0.5
    assert near["rmse"] == MAX_ACTUAL / 2


def test_h03_range_check_on_api_and_cli(tmp_path, capsys):
    data = pd.DataFrame(
        {
            "series_id": ["001", "001"],
            "period": ["2024-01-01", "2024-02-01"],
            "actual": [MAX_ACTUAL, MAX_ACTUAL],
        }
    )
    assert forecast(data, ForecastConfig()).summary["series_count"] == 1
    source = tmp_path / "input.csv"
    target = tmp_path / "reports"
    data.to_csv(source, index=False)
    args = ["run", "--input", str(source), "--output-dir", str(target)]
    assert main(args) == 0
    data["actual"] = 1e308
    with pytest.raises(ValueError, match="actual exceeds supported maximum"):
        forecast(data, ForecastConfig())
    data.to_csv(source, index=False)
    absent = tmp_path / "invalid"
    with pytest.raises(SystemExit, match="2"):
        main(["run", "--input", str(source), "--output-dir", str(absent)])
    assert "actual exceeds supported maximum" in capsys.readouterr().err
    assert not absent.exists()
