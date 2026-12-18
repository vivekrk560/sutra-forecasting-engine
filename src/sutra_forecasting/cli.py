"""Command-line entry point."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from . import ForecastConfig, forecast
from .csv_input import read_demand_csv
from .reporting import write_reports


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the engine, and write reports."""
    parser = argparse.ArgumentParser(prog="sutra-forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", argument_default=argparse.SUPPRESS)
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--config", type=Path)
    run.add_argument("--frequency")
    run.add_argument("--cutoff")
    run.add_argument("--gap-policy", choices=("strict", "fill_zero"))
    for name in (
        "horizon",
        "seasonal-period",
        "min-train",
        "step",
        "min-folds",
        "max-folds",
    ):
        run.add_argument(f"--{name}", type=int)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--spreadsheet-safe", action="store_true")
    run.add_argument("--models", type=lambda value: tuple(value.split(",")))
    run.add_argument("--strategy")
    run.add_argument("--holdout", action=argparse.BooleanOptionalAction)
    options = vars(parser.parse_args(argv))
    options.pop("command")
    source = options.pop("input")
    output_dir = options.pop("output_dir")
    config_path = options.pop("config", None)
    overwrite = options.pop("overwrite", False)
    spreadsheet_safe = options.pop("spreadsheet_safe", False)
    started = perf_counter()
    try:
        settings = (
            json.loads(config_path.read_text(encoding="utf-8-sig"))
            if config_path
            else {}
        )
        if not isinstance(settings, dict):
            raise TypeError("config must be a JSON object")
        config = ForecastConfig(**(settings | options))
        raw = source.read_bytes()
        data = read_demand_csv(raw, config.series_column, config.period_column)
        names = [
            "forecasts",
            "model_selection",
            "backtest_predictions",
            "backtest_metrics",
            "holdout_metrics",
            "validation",
            "model_failures",
        ]
        outputs = [output_dir / f"{name}.csv" for name in names]
        outputs.extend(output_dir / f"run_summary.{ext}" for ext in ("json", "md"))
        reserved = {source.resolve()}
        if config_path:
            reserved.add(config_path.resolve())
        if any(path.resolve() in reserved for path in outputs):
            raise ValueError(
                "report paths cannot overwrite input or configuration files"
            )
        result = forecast(data, config)
        summary = result.summary | {
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "runtime_seconds": perf_counter() - started,
            "version": "0.1.0.dev0",
            "spreadsheet_safe_csv": spreadsheet_safe,
        }
        write_reports(
            output_dir,
            {name: getattr(result, name) for name in names},
            "run_summary",
            summary,
            overwrite=overwrite,
            spreadsheet_safe=spreadsheet_safe,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
