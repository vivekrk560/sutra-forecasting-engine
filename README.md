# Sutra Forecasting Engine

**Reproducible statistical demand forecasting · chronological model validation · transparent decision evidence**

[![CI](https://github.com/vivekrk560/sutra-forecasting-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vivekrk560/sutra-forecasting-engine/actions/workflows/ci.yml)
[![Release audit](https://github.com/vivekrk560/sutra-forecasting-engine/actions/workflows/release-audit.yml/badge.svg?branch=main)](https://github.com/vivekrk560/sutra-forecasting-engine/actions/workflows/release-audit.yml)

| Development milestone | Python verified | Registered models | Latest verified coverage |
| :--- | :--- | ---: | ---: |
| 0.1.0.dev0 | 3.11 and 3.12 | 9 | 95% |

Sutra Forecasting Engine is a CPU-friendly Python library and command-line tool for forecasting nonnegative demand across multiple time series. It is designed for demand planning, inventory planning and analytical model evaluation, with a focus on **fair model comparisons, reproducible experiments and auditable forecasts**.

Rather than selecting a single model for every series, the engine evaluates eligible candidates on common chronological windows, records the evidence supporting selection, refits the selected model and produces future forecast buckets.

[Quickstart](#quickstart) · [Models](#model-library) · [Architecture](#architecture) · [Verified demonstration](#verified-demonstration) · [Quality evidence](#quality-and-verification)

## Capabilities

- Daily, Monday-start weekly and month-start monthly demand histories.
- Per-series validation of dates, gaps, duplicate keys, nonnegative actuals and staleness.
- Nine registered statistical models, including intermittent-demand methods.
- Expanding-window rolling-origin backtests; optional demand-pattern candidate routing based on ADI and CV².
- Per-series model selection, optional frozen holdout evaluation and final refitting.
- Portfolio comparison on shared series/origin/target/lead support, with explicit coverage.
- WAPE, MAE, RMSE and signed bias, with undefined zero-denominator metrics represented as null.
- Transparent all-zero, short-history, convergence-failure and fallback handling.
- CSV reports, machine-readable JSON metadata, CLI and typed Python API.

## Architecture

```mermaid
flowchart TD
    A["Demand history: CSV or DataFrame"] --> B["Validation and calendar alignment"]
    B --> C["Candidate eligibility and optional demand-pattern routing"]
    C --> D["Expanding-window rolling-origin backtests"]
    D --> E["Comparable scores and model ranking"]
    E --> F["Optional frozen holdout evaluation"]
    E --> G["Refit and generate future forecasts"]
    F --> G
    G --> H["Forecasts and selection evidence"]
    D --> I["Portfolio metrics on shared support"]
    B --> J["Validation audit"]
    D --> K["Model failure audit"]
    H --> L["CSV and JSON reports"]
    I --> L
    J --> L
    K --> L
```

When holdout is enabled, the final H buckets are reserved **before** model selection when sufficient history exists. The frozen holdout model is evaluated separately. A demand-restart case may trigger a separately identified production re-selection after that holdout has been scored. See [methodology](docs/methodology.md) for the exact policy and limitations.

## Model library

| Family | Model | Configuration ID |
| --- | --- | --- |
| Baseline | Naive (last observation) | naive |
| Baseline | Seasonal naive | seasonal_naive |
| Baseline | Trailing mean | trailing_mean |
| Smoothing | Simple exponential smoothing | ses |
| Smoothing | Holt additive trend | holt |
| Smoothing | Additive Holt-Winters seasonal | ets_additive |
| Intermittent | Croston | croston |
| Intermittent | Syntetos–Boylan approximation | sba |
| Intermittent | Teunter–Syntetos–Babai | tsb |

Model eligibility depends on training length and observed demand. Statistical smoothing uses statsmodels; baseline and intermittent estimators use documented numerical methods. Candidates must complete all required comparison folds to qualify for ranking.

## Quickstart

Use Python 3.11 or 3.12 in an active virtual environment. From the repository root:

```bash
python -m pip install -c constraints.txt -e ".[dev]"
python examples/generate_synthetic.py --seed 42 --output artifacts/synthetic.csv
sutra-forecast run --input artifacts/synthetic.csv --frequency MS --cutoff 2024-12-01 --horizon 3 --min-train 24 --holdout --output-dir artifacts/demo
```

The generator creates synthetic series with level, trend, seasonal, trend-seasonal, erratic, intermittent, lumpy, cessation, all-zero, short, outlier and shift patterns. A separate invalid fixture can be generated using the --invalid-output option.

Run sutra-forecast run --help for supported options. Configuration precedence is package defaults, JSON supplied with --config, then explicit CLI flags. Existing reports require --overwrite to replace them.

### Input data contract

Canonical long-format input accepts three columns:

| series_id | period | actual |
| --- | --- | ---: |
| 001-level | 2021-01-01 | 25.0 |
| 001-level | 2021-02-01 | 25.0 |
| 001-level | 2021-03-01 | 25.0 |

These are the first three rows for the constant-level series in the synthetic generator; they are an illustration of the schema, not a complete history. Series identifiers preserve leading zeroes. Date strings must represent valid bucket starts. Missing buckets are not assumed to be zero unless explicitly configured. The cutoff is inclusive; future forecasts anchor to each series's last accepted period, so stale series may have earlier forecast origins.

See [data contract](docs/data_contract.md) for field mapping, calendars, spreadsheet-safe export and numeric bounds.

### Python API

```python
import pandas as pd
from sutra_forecasting import ForecastConfig, forecast

history = pd.read_csv(
    "artifacts/synthetic.csv",
    dtype={"series_id": str, "period": str},
)
config = ForecastConfig(
    frequency="MS",
    cutoff="2024-12-01",
    horizon=3,
    min_train=24,
    holdout=True,
)
result = forecast(history, config)

print(result.forecasts.head())
print(result.model_selection.head())
print(result.summary)
```

## Verified demonstration

The documented seed-42 monthly run (cutoff 2024-12-01, horizon 3, minimum training length 24, holdout enabled) produced the following observed results:

| Measured output | Result |
| --- | ---: |
| Forecasted histories | 12 |
| Future forecast rows | 36 |
| Scored holdouts | 11 |
| Unavailable holdouts | 1 |
| Stale histories | 1 |
| Audited convergence failures during comparison | 20 |

All 12 histories received forecasts, including explicitly labeled fallback cases where applicable. This synthetic run demonstrates the workflow and its failure auditing; it is not a claim of production accuracy. The earlier results are documented in [AI_ASSISTANCE.md](AI_ASSISTANCE.md), with follow-up regression evidence in [technical review resolution](docs/technical_review_resolution.md).

### Visualize your generated results

After the quickstart, install the optional plotting dependency with python -m pip install matplotlib in a suitable environment. The following example plots actual demand, backtest predictions from the naive baseline, and the final selected-model forecast for a synthetic seasonal series. It also compares WAPE for the candidates on that same series. The charts are generated from your run's actual CSV outputs, not pre-filled scores.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sid = "003-seasonal"
out = Path("artifacts/demo")
history = pd.read_csv("artifacts/synthetic.csv", parse_dates=["period"])
future = pd.read_csv(out / "forecasts.csv", parse_dates=["target_period"])
pred = pd.read_csv(out / "backtest_predictions.csv", parse_dates=["target_period"])
metrics = pd.read_csv(out / "backtest_metrics.csv")

h = history.loc[history["series_id"].eq(sid)].sort_values("period")
f = future.loc[future["series_id"].eq(sid)].sort_values("target_period")
b = pred.loc[
    pred["series_id"].eq(sid) & pred["model_id"].eq("naive")
].sort_values("target_period")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(h["period"], h["actual"], label="Actual demand")
ax.plot(b["target_period"], b["forecast"], "--", label="Naive backtest")
ax.plot(f["target_period"], f["forecast"], "o--", label="Selected future forecast")
ax.set(title=f"Synthetic demand: {sid}", ylabel="Demand units")
ax.legend()
fig.tight_layout()
fig.savefig(out / "actual_vs_forecast.png", dpi=150)

comparison = metrics.loc[
    metrics["scope"].eq("series")
    & metrics["series_id"].eq(sid)
    & metrics["horizon_index"].isna()
    & metrics["comparison_status"].eq("COMPARABLE")
].dropna(subset=["wape"]).sort_values("wape")
if not comparison.empty:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(comparison["model_id"], 100 * comparison["wape"])
    ax.invert_yaxis()
    ax.set(title=f"Comparable rolling-origin results: {sid}", xlabel="WAPE (%)")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
```

The quickstart uses non-overlapping evaluation windows (step defaults to horizon). Ranking-fold WAPE is selection evidence, not an independent holdout estimate. Portfolio model comparisons should use the panel_common scope and check coverage; do not rank model-specific results over different populations.

## Output reports

| File | Purpose |
| --- | --- |
| forecasts.csv | Future dates, selected model, forecast values and status |
| model_selection.csv | Candidate eligibility, ranks, selection reasons and metrics |
| backtest_predictions.csv | Historical origin/target/lead-level forecast decisions |
| backtest_metrics.csv | Series and portfolio metrics, with comparable support and coverage |
| holdout_metrics.csv | Separate frozen-holdout evidence when available |
| validation.csv | Data quality and calendar flags |
| model_failures.csv | Fit failures and reasons |
| run_summary.json | Machine-readable run metadata and source hash |
| run_summary.md | Human-readable run summary |

Undefined metrics are empty CSV cells or JSON null. Canonical exports preserve identifiers. For spreadsheet-facing copies of untrusted input, use --spreadsheet-safe and review the data-contract caveats.

## Quality and verification

The main-branch revision cae01e2 was verified on Python 3.11 and 3.12 on 18 December 2026. Both hosted jobs passed Ruff linting, formatting, mypy, **22 tests** with **95% statement coverage**, and source archive/wheel builds. The release audit reported no known vulnerabilities in the resolved dependency environment at that time and no Gitleaks findings across 11 reachable commits.

- [Verified CI run](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50276868489)
- [Verified release audit](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50276868490)
- [Technical review and resolved findings](docs/technical_review_resolution.md)

Run the quality gates locally after installing the development extras:

```bash
ruff check .
ruff format --check .
mypy
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=85
python -m build
```

## Repository guide

```text
src/sutra_forecasting/   Engine, models, validation, evaluation, API and CLI
tests/                  Numerical and end-to-end regression tests
examples/               Seeded synthetic data and runnable examples
docs/                   Architecture, data contract, methodology and decisions
.github/workflows/      CI and release-audit workflows
```

- [Architecture notes](docs/architecture.md)
- [Technical specification](SPECIFICATION.md)
- [Methodology and public references](docs/methodology.md)
- [Independent AI-assisted technical review](TECHNICAL_REVIEW.md)
- [Contribution guide](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Development roadmap

These are potential future milestones, **not implemented features** of the current version:

- Nested rolling validation and additional statistical models (e.g. ARIMA, Theta).
- External causal variables, calendar and promotion effects.
- Machine-learning candidate models and probabilistic forecast intervals.
- Hierarchical reconciliation, model extensions and performance benchmarking.
- Integration with complementary data profiling and demand-sensing workflows.

The current engine produces point forecasts only. It does not currently model lost sales, stockouts, external regressors or hierarchical reconciliation. Selection-fold performance can be optimistic; use the separate holdout when available and interpret fallback and stale forecasts carefully.

## AI-assisted development and licensing

This is an ongoing AI-assisted portfolio project. Codex assistance, actual verification commands, technical-review outcomes and unresolved checks are documented in [AI_ASSISTANCE.md](AI_ASSISTANCE.md). Demonstrations use synthetic data and public forecasting methods; maintainer review and release approval remain pending.

**License: [Sutra Forecasting Engine Evaluation License v1.0](LICENSE).** Copyright © 2026 Vivek Ram Kondapalli. The owner has authorized public evaluation under the license. Internal evaluation, inspection, local testing and benchmarking are permitted; production deployment, commercial redistribution and use in commercial products or services require separate written permission, subject to applicable law and GitHub terms. This is source-available proprietary software, not open source. Third-party dependencies retain their respective terms. See the [release checklist](docs/release_checklist.md) for remaining release decisions.
