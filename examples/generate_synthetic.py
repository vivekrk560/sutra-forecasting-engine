"""Generate a reproducible monthly demand panel and optional invalid fixtures."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(seed: int = 42) -> pd.DataFrame:
    """Return synthetic histories with distinct demand patterns."""
    rng = np.random.default_rng(seed)
    index = np.arange(48)
    season = 10 * np.sin(2 * np.pi * index / 12)
    sparse = index % 5 == 0
    series = {
        "001-level": np.full(48, 25.0),
        "002-trend": 10 + index * 1.5,
        "003-seasonal": 30 + season,
        "004-trend-seasonal": 30 + index + season,
        "005-erratic": rng.lognormal(2, 1.3, 48),
        "006-intermittent": np.where(sparse, 30.0, 0.0),
        "007-lumpy": np.where(sparse, rng.lognormal(3, 1.5, 48), 0.0),
        "008-cessation": np.where(index < 32, 25.0, 0.0),
        "009-zero": np.zeros(48),
        "010-short": np.array([3.0, 6.0, 8.0]),
        "011-outlier": np.where(index == 30, 180, 15 + (index % 7)),
        "012-shift": np.where(index < 32, 20.0, 40.0),
    }
    dates = pd.date_range("2021-01-01", periods=48, freq="MS").strftime("%Y-%m-%d")
    rows = [
        (key, period, float(value))
        for key, values in series.items()
        for period, value in zip(dates, values)
    ]
    return pd.DataFrame(rows, columns=["series_id", "period", "actual"])


def main() -> None:
    """Write a normal panel plus a separate invalid panel when requested."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--invalid-output", type=Path)
    args = parser.parse_args()
    data = generate(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    if args.invalid_output:
        if args.invalid_output.resolve() == args.output.resolve():
            parser.error("--invalid-output must differ from --output")
        missing = data[data["series_id"].eq("001-level")].drop(index=1)
        duplicate = data[data["series_id"].eq("002-trend")]
        invalid = pd.concat([missing, duplicate, duplicate.iloc[[0]]])
        args.invalid_output.parent.mkdir(parents=True, exist_ok=True)
        invalid.to_csv(args.invalid_output, index=False)


if __name__ == "__main__":
    main()
