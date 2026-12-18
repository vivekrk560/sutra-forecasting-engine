# Sutra Forecasting Engine

Compare demand forecasts on common chronological folds, then refit and predict future buckets separately for each series.

## Quickstart

Use Python 3.11 or 3.12 in a virtual environment.

```sh
python -m pip install -c constraints.txt -e ".[dev]"
python examples/generate_synthetic.py --seed 42 --output artifacts/synthetic.csv
sutra-forecast run --input artifacts/synthetic.csv --frequency MS --horizon 3 --output-dir artifacts/demo
```

Run `sutra-forecast run --help` for options. Configuration is resolved from package defaults,
then JSON passed with `--config`, then explicit command-line flags. Existing report files
require `--overwrite`. The example also accepts `--invalid-output` for a separate gap and
duplicate fixture.

## Python API

```python
import pandas as pd
from sutra_forecasting import ForecastConfig, forecast

data = pd.read_csv("artifacts/synthetic.csv", dtype={"series_id": str, "period": str})
result = forecast(data, ForecastConfig(frequency="MS", horizon=3))
print(result.summary)
```

The CLI writes `forecasts.csv`, `model_selection.csv`, `backtest_predictions.csv`, `backtest_metrics.csv`, `holdout_metrics.csv`, `validation.csv`, `model_failures.csv`, `run_summary.json`, and `run_summary.md`. Undefined values appear as empty CSV cells or JSON null.
Machine-readable metadata are in `run_summary.json`.

The [data contract](docs/data_contract.md) explains mapping, calendars, missing buckets and
staleness. See the [methodology](docs/methodology.md) for metric definitions and limitations,
and [contributor instructions](CONTRIBUTING.md) for checks. Licensing is pending.

## Verified sample

The seed 42 monthly panel with cutoff 2024-12-01 produced 12 forecasted histories and 36 future rows, 1 stale history, 11 scored holdouts and 1 unavailable holdout. 20 convergence failures were audited during comparison; all series received forecasts.
The forecasting run used --holdout and --min-train 24 to make additive seasonal models eligible.
The [verification record](AI_ASSISTANCE.md) lists the local test commands and remaining checks.

See the [technical review resolution](docs/technical_review_resolution.md) for
regressions, current hosted verification and release-audit evidence.
