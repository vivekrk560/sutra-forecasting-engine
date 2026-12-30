# Sutra Forecasting Engine — Codex implementation brief

**Repository:** `sutra-forecasting-engine` | **Python package:** `sutra_forecasting` | **Target release:** v0.1.0  
**Owner:** Vivek Ram Kondapalli | **Status:** implementation specification, not completed software  
**Purpose:** Independently developed, modular statistical time-series forecasting engine with reproducible model comparison and rolling-origin validation.

## 1. Instructions to Codex

Act as the implementation engineer. Build an installable, tested Python repository in the current folder. First read this brief, any AGENTS.md and existing files; inspect Git status and preserve user changes. Make a concise execution plan and incrementally implement, test and document the code. Do not stop after scaffolding; deliver a complete v0.1 vertical slice. Do not generate fake results, mock production forecasts, empty public modules, or claim checks passed when they were not run. If a dependency or environment is unavailable, report it clearly and preserve a working subset.

Use Codex as the coding assistant. Record actual assistance in `AI_ASSISTANCE.md`, including tasks, tool used and tests run. Do not claim Claude, Grok, ChatGPT or a human reviewed the implementation unless that really occurred. Technical decisions and final responsibility belong to the maintainer. This is a general portfolio project; any later paid coding-assistant evaluation must follow that project's actual eligibility and outside-AI rules.

**Clean-room/IP rule:** use synthetic data, public formulas, original requirements and permitted libraries only. Never access/copy employer or customer scripts, confidential data, enterprise model settings, credentials, or internal documents. No hidden API keys, no network calls at runtime. The original proposal was MIT; on 30 December 2026 the owner confirmed copyright and publication rights and approved the proprietary Sutra Forecasting Engine Evaluation License v1.0 (see LICENSE). Public evaluation is permitted subject to that license; commercial rights remain reserved. Never create/push a remote or modify repo visibility without owner approval.

## 2. Product definition and scope

The goal is a library and CLI for non-negative demand forecasting across a panel of time series. It must receive history, determine candidate models, evaluate comparable chronological backtests, select models using documented criteria, train on all available historical data up to the requested cutoff, and emit future point forecasts and transparent performance tables.

Initial capabilities:
- Canonical monthly, weekly and daily time series.
- Deterministic data preparation and validation.
- Naive, seasonal naive, trailing mean, SES, Holt (additive trend), Holt-Winters/ETS additive seasonality, Croston, SBA, and TSB estimators.
- Shared typed model interface with explicit eligibility and fit/predict diagnostics.
- Expanding-window rolling-origin evaluation; per-series and panel error metrics, by horizon and model.
- Refit winner and generate exactly H future buckets. Single-series and panel support.
- Model failures, insufficient history, all-zero and zero-denominator situations handled transparently.

Out of scope for v0.1: proprietary engine compatibility, external regressors/promo calendars, deep learning, probabilistic intervals, hierarchy reconciliation/disaggregation, forecast overrides, stockouts and lost sales correction, service-level optimization, GPU, APIs/database/web UI, cloud orchestration. Future versions can add these behind defined interfaces. EDA engine is separately installable; do not import its repo or require that it exists in the same directory. Allow an optional independent EDA candidate CSV in future; initial engine works without it.

## 3. Shared data contract

Use CSV or pandas DataFrame in canonical long format.

| Field | Type | Required | Meaning |
|---|---|---|---|
| series_id | non-empty string | Yes | Stable DFU identifier, preserve leading zeroes |
| period | ISO date string | Yes | Bucket start |
| actual | finite float >= 0 | Yes | Observed demand |

Input field mapping via explicit config; additional metadata optional and must not change keys implicitly. Frequency must be expressly provided: D (daily), W-MON (ISO Monday-start), MS (month-start). Reject mixed or off-grid timestamps, timezone ambiguity, invalid numbers, duplicates by (series_id, period), negative actuals, missing keys/values. Sort ascending within series. Missing periods are not zeros: default strict policy flags/excludes series with gaps, and explicit opt-in `fill_zero` is allowed only under known no-demand semantics, recorded in audit. Never silently discard series or overwrite source data. Invalid global schema fails command; individual invalid series get status and reasons even when other series succeed.

Declare cutoff/date and forecast horizon in config; history after cutoff is explicitly excluded. Anchor requested forecast horizon to the last permitted observation per series by default; disclose differing origins. A stale series must be flagged relative to configured/as-of date, not fabricated through the missing period. If a global common forecast origin is required, require the series to have complete history to that origin (or explicit justified regularization); distinguish stale from eligible.

Config defaults: MS, horizon 3 or explicitly supplied, seasonal period 12 (weekly 52/daily 7 when selected; user override), min training 12, evaluation step H, min completed folds 3, metric WAPE with MAE fallback if undefined, nonnegative forecast boundary. Validate all settings including integer positive lengths, smoothing parameters (0 < alpha,beta <= 1), model IDs and strategy. Provide optional last-N-fold cap to control resource use.

## 4. Engineering architecture and dependencies

Use Python 3.11+; CI Python 3.11 and 3.12. pandas/numpy plus statsmodels for conventional Holt/ETS fitting (additive, no multiplicative zero issues). For dev use pytest, pytest-cov, Ruff, mypy and build. Record reproducible dependencies with a tested constraints file or actual lock mechanism. No proprietary forecast package, external service, notebook-only runtime or GPU. Keep simple and CPU-friendly on standard laptops.

```text
sutra-forecasting-engine/
  .github/workflows/ci.yml
  .gitignore
  AGENTS.md
  AI_ASSISTANCE.md
  README.md
  CONTRIBUTING.md
  CHANGELOG.md
  LICENSE (owner-approved evaluation terms)
  pyproject.toml
  src/sutra_forecasting/
    __init__.py
    cli.py
    config.py
    schemas.py
    validation.py
    metrics.py
    classification.py
    models/
      __init__.py
      base.py
      baselines.py
      exponential_smoothing.py
      intermittent.py
      registry.py
    backtesting.py
    selection.py
    engine.py
    reporting.py
  tests/
    unit/
    integration/
    fixtures/
  examples/
    generate_synthetic.py
    run_forecasting.py
    monthly_config.json
  docs/
    architecture.md
    methodology.md
    data_contract.md
    decisions/
```

Define public `ForecastConfig`, `ForecastResult`, and `forecast(data: pd.DataFrame, config: ForecastConfig) -> ForecastResult`. Result exposes forecasts, selection table, backtest details and metrics, validation/audit. Define `BaseForecaster` abstract class or Protocol with model name, `is_eligible(history, config)` returning structured status, `fit(history)`, `predict(horizon)` returning finite numeric vector of length H, and serializable diagnostics/parameters. Model instances must be fresh per series and origin; no global fitted state. The registry maps stable IDs to factory functions, never uses eval/dynamic imports from user input. Keep orchestrator separate from numerical methods and dataframe IO.

## 5. Numerical model specifications

All algorithms work on a complete numeric regular history only; use actuals strictly before a forecast origin. Validate H. Handle all-zero series by an explicit zero forecast and status ALL_ZERO rather than optimizer failures. Outputs may be clipped to zero for demand applications; apply consistent policy during validation and final forecast, log number clipped, and document potential impact. Do not round numeric forecasts by default.

| Model ID | Required specification |
|---|---|
| naive | Repeat the last observed value for H |
| seasonal_naive | Repeat final complete seasonal cycle, with correct phase across H; eligibility at least one period in training, recommendation requires meaningful season length and adequate history |
| trailing_mean | Arithmetic mean of last k periods (default 3), repeated for H; min k observations |
| ses | Simple exponential smoothing, additive level only; statsmodels or original verified deterministic implementation |
| holt | Additive level/trend; statsmodels with explicit initialization and optimizer diagnostics |
| ets_additive | Additive trend and seasonal components (no multiplicative); at least two complete seasonal cycles; documented statsmodels implementation/fit configuration |
| croston | Smooth positive demand sizes and event intervals independently; output constant expected demand per bucket |
| sba | Bias-adjusted Croston estimate with the common same-alpha interval smoothing convention |
| tsb | Smooth occurrence probability each bucket and positive demand size at events; output expected per-bucket demand |

SES/Holt/ETS: set explicit initialization, deterministic data and optimizer options; record convergence/fit failures. Do not silently accept nonfinite output. Catch and report specific numerical exceptions; no broad exception swallowing. Confirm statsmodels API via installed-version documentation when implementing. SES/Holt minimum eligibility use defensible documented values, e.g., 2 and 4 observations; ensure actual model fits. ETS eligibility >= 2 seasonal cycles and enough data for chosen configuration.

### Intermittent demand details

For Croston/SBA use common alpha for both size and interval. If first positive at index j (0-based), initialize smoothed size z=y[j], smoothed inter-arrival p=j+1 (explicit project convention includes initial wait). Thereafter, on positive event at index t, update z = alpha*y[t]+(1-alpha)*z and p = alpha*(t-last_event)+(1-alpha)*p, set last_event=t. Between events leave z,p unchanged. Croston forecast z/p; SBA forecast (1-alpha/2)*z/p. This is rate per period, not event occurrence prediction. Require at least 2 positives for normal intermittent candidate, with documented sparse fallback to naive or trailing mean. All-zero -> explicit zero.

For TSB, initialize at first positive z=y[j] and probability q=1/(j+1) (project initialization convention). For each later period with indicator I=1 when y[t]>0 else 0, q=beta*I+(1-beta)*q. If I=1 update z=alpha*y[t]+(1-alpha)*z; otherwise keep z. Forecast z*q constant across future horizons using final fitted state (do not assume unobserved future events are zeros). An observed stretch of zeros decays probability; test this property. Alpha=beta=0.1 defaults; configurable. Document variants/initialization and avoid claiming unbiasedness in every situation.

Do not tune arbitrary hyperparameters against a holdout. For v0.1 use fixed configured parameters or train-only statsmodels estimation, not global grid search. Future hyperparameter search requires nested rolling validation or distinct tuning/test windows.

### Candidate selection

Expose two strategies: `all_eligible` default for transparent benchmarks and optional `demand_pattern` routing using ADI=n/k and population CV² on positive demand sizes (thresholds 1.32 and 0.49; low <= boundary). Classify only from history available at the relevant origin. To preserve comparability in model selection, compute pattern routing on the initial training prefix before evaluated windows and fix that candidate list for all folds; final fit uses all cutoff history. Smooth/erratic: naive, trailing mean, SES/Holt, seasonal naive and additive ETS if eligible. Intermittent/lumpy: add Croston/SBA/TSB and retain transparent simple baselines. All-zero handled explicitly. Short series: use a clearly labeled fallback (naive for at least one observed value), with NOT_VALIDATED when backtest evidence insufficient. No unsupported model should win via omission of difficult folds.

## 6. Leakage-free backtesting and metrics

Let origin be last training index t; training window [0..t], test [t+1..t+H]. Use expanding windows with fixed step (default H), completed folds only. Candidate model eligibility must hold at the initial fold and each compared fold. Export every successful prediction with series_id, model_id, origin_date, target_period, horizon_index, actual, forecast, absolute_error, signed_error, fit status. Store failures separately with reason. Candidates that fail even one required fold cannot be compared as if they had completed all folds; exclude from primary ranking, record status, allow optional diagnostics on partial data.

Evaluate scoring over identical series/origin/target rows, H and fold set:
- MAE = SUM(abs(F-A))/count.
- RMSE = sqrt(MEAN((F-A)^2)).
- WAPE = SUM(abs(F-A))/SUM(A). Fraction; label percentage only when multiplied by 100.
- Signed bias = SUM(F-A)/SUM(A). Positive overforecast, negative underforecast.
- If total actual zero, WAPE and normalized bias undefined/null; MAE/RMSE remain defined with valid observations. No division by epsilon or reported 100% accuracy.
- Optional MASE when training scale exists and >0; compute per fold from actual training only, otherwise null (defer if complexity).
- Pool numerator/denominator for portfolio WAPE, not mean of individual WAPEs. Use full-precision intermediate values. Track denominator and count in each aggregation. For horizon-specific results group by lead only; include counts.
- When step < H is explicitly enabled, the same target can occur at different origins; report this and interpret primary metric as pooled forecast-decision error, not unique calendar-period demand totals.

Selection: rank comparable eligible models using pooled WAPE; if denominator zero for all compared models, use MAE. Tie within a documented absolute numeric tolerance (e.g., 1e-10) -> configured deterministic preference list (favor simpler baselines). Record full candidate metrics, eligibility, fold counts, errors, winning reason, fallback and denominator. Do not compare different amounts of history or silently switch primary metric by model. If the winner fails when refit on full cutoff history, try next valid ranked model and document reason; fallback naive if necessary and explicitly label it. Validate final forecast length and dates.

Model selection and performance reporting on the same rolling folds are optimistic selection estimates. Label them as such and do not market them as unbiased expected future accuracy. Implement a configurable optional final untouched holdout of H buckets only if there is enough history: select model using earlier inner folds, refit only through the holdout origin, report holdout metrics separately with explicit origin, then refit the frozen model on all available history for future forecast. If holdout insufficient, mark NOT_AVAILABLE; do not leak holdout into routing, tuning, or selection. Include at least one end-to-end test to validate that holdout outcomes cannot affect the previously frozen selection. If holdout feature is deferred due to a blocker, do not claim unbiased validation; mark milestone incomplete.

## 7. CLI and reports

Provide `sutra-forecast run` and module command `python -m sutra_forecasting.cli`. Example:

```bash
python -m pip install -e ".[dev]"
python examples/generate_synthetic.py --seed 42 --output examples/synthetic_monthly.csv
sutra-forecast run --input examples/synthetic_monthly.csv --frequency MS --horizon 3 --output-dir artifacts/forecast
```

Support explicit config file (JSON), --frequency, --seasonal-period, --horizon, --min-train, --step, --models, --cutoff and --output-dir; document override precedence and invalid config messages. No silent overwrites; allow explicit --overwrite. Stable schemas for:
1. `forecasts.csv`: series_id, cutoff/origin, target_period, horizon_index, selected_model, forecast, forecast_status. Exactly H rows per forecasted series; no predictions masquerading as historical actuals.
2. `model_selection.csv`: per series per candidate, rank, eligibility, fold counts, MAE/RMSE/WAPE/bias, denominator, failures and selection/refit reason. Include all input series statuses.
3. `backtest_predictions.csv`: origin-target detail with error fields.
4. `backtest_metrics.csv`: per-series/method/horizon and panel/method/horizon, with correct totals and sample counts; selected-model portfolio metrics counted once per required forecast decision.
5. `holdout_metrics.csv`: independent holdout evidence (when available) distinct from ranking metrics.
6. `validation.csv` and `model_failures.csv`: audit issues and detailed model status.
7. `run_summary.json`, `run_summary.md`: input hash, config, code version, data window, h, fold counts, model coverage, warnings, limitations and runtime from actual run.

CSV emits missing numeric values empty, JSON uses null not NaN/Infinity. Stable sorting and schema. Forecast outputs have deterministic numbers within tolerances for a pinned environment. No runtime randomness except seeded generation; runtime metadata naturally varies. Do not report sample performance until actually generated.

Synthetic dataset generator: seeded reproducible non-negative series (36–60 monthly periods), constant level, linear trend, seasonal, trend+seasonal, noisy/erratic, intermittent, lumpy, recent demand cessation, all-zero, short, plus invalid separate fixtures. Use no actual customer names, business records or external downloads.

## 8. Mandatory verification and quality gates

Write tests using small hand-derived series with numeric tolerances:
- Naive [1,2,3] -> [3,3]; seasonal naive with seasonal_period=3, [1,2,3,4,5,6], H=5 -> [4,5,6,4,5]; trailing mean last three -> expected constant.
- Croston/SBA exact step: data [0,10,0,20] with alpha=0.5. First event at index 1 -> z=10,p=2. Second event gap=2 -> z=15,p=2 -> Croston=7.5; SBA=5.625.
- TSB with above series alpha=beta=0.5: first event q=0.5,z=10; zero q=0.25; second event q=0.625,z=15; forecast=9.375. Appending observed zeros lowers forecast without changing size; future predict(H) constant.
- SES/Holt/ETS smoke tests on deterministic constant/trend/seasonal data, finite nonnegative results and correct H; no brittle optimizer exact equality.
- WAPE example A=[10,20], F=[8,25] -> 7/30, bias=3/30, MAE=3.5. Zero denominator returns null for WAPE and normalized bias; no mean-of-WAPEs aggregation.
- Dates (daily, Monday-weekly, month-start), exact H, unique keys, cutoff, no future leakage, comparable folds, model failure and fallback, all-zero, short/faulty series, config schema and deterministic tie breaking.
- End-to-end CLI from synthetic CSV, output schema, selected-model consistency, independent holdout separation, no-overwrite and reproducibility.
- Leakage test: mutate actuals after a selected origin; predictions at that origin must not change. Modify holdout actuals; frozen selection must not change. Verify final refit uses permitted cutoff only.

Run Ruff lint and format check, mypy for package, and pytest with coverage target >=85% (exclude only documented justified paths). GitHub Actions CI workflow on push/PR tests Python 3.11 and 3.12, installs dev extras, runs all gates and builds package with python -m build. If a gate cannot run, document reason and do not claim success. Include meaningful tests rather than writing tests simply for coverage. Never disable quality gates to hide failures. Use explicit logging and errors; concise public docstrings, type annotations and readable names.

## 9. Repository professionalism and authentic AI use

Create `AGENTS.md` describing project conventions, testing commands, no leakage, no proprietary material, and instructions to read this specification. README contains quickstart, public API example, data contract, algorithm summaries, scope and limitations, reproducible actual example outputs. Docs architecture and decisions should explain model registry, common validation folds, zero denominator, cutoff, intermittent initialization, clipping and selection optimism. CHANGELOG and CONTRIBUTING explain how to add/verify models. AI_ASSISTANCE.md states what assistant generated, what actually ran, human review status and sources/license diligence. No invented authorship.

Use local Git only after inspecting intended repo. If new, initialize locally. Use meaningful conventional commits if owner author identity and commit permission are configured: `chore: scaffold package and tests`, `feat: implement baseline and intermittent models`, `feat: add rolling origin validation`, `test: verify leakage and fallback`. Do not fabricate identity, authorship, complex history, or fake PR discussions. No credential prompts in code; no remote push/public repository without approval. Prepare a proposed public release checklist including IP review, actual human review, license confirmation, security/secret check and passing tests.

## 10. Milestones, deliverables and acceptance

- M0: inspect directory; confirm input schema, package/CI scaffold and interface design.
- M1: validation, baseline and intermittent algorithms with numerical unit tests.
- M2: statsmodels SES/Holt/ETS adapters and eligibility/failure tests.
- M3: model registry, rolling-origin engine, comparable scoring and model selection; holdout logic.
- M4: final refit and forecasting, CLI/reporting, synthetic examples, integration tests.
- M5: full quality verification, docs, actual sample run, Git status and handoff.

Definition of done: install in fresh environment; run sample; produce all required outputs for a synthetic panel; no proprietary data; correct forecast dates and values; transparent failed-model/series audit; all local quality gates pass; actual coverage reported; no unimplemented public features. Verify package builds, CLI help works, representative outputs match numerical expectations and Git diff is reviewable. Report not-yet-done components rather than claiming completion. Final report should include implementation summary and file list, exact test commands/results, coverage, demo output location, assumptions, Git status and suggested next five issues.

Backlog only (not v0.1): tuning with nested validation, Theta/ARIMA/Prophet, exogenous regressors, ML/DL models, prediction intervals, hierarchical reconciliation, model plugin packaging, benchmarking performance and demand sensing. Treat each as a genuine independently testable enhancement for future engineering work, not a fabricated defect or paid-evaluation submission.

## 11. Public methodology references

- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, forecaster's toolbox and rolling-origin cross-validation: https://otexts.com/fpp3/toolbox.html
- Syntetos, Boylan & Croston (2005), demand pattern classification: https://doi.org/10.1057/palgrave.jors.2601841
- SAP HANA PAL, Croston TSB method documentation (probability and size smoothing): https://help.sap.com/docs/SAP_HANA_PLATFORM/319d36de4fd64ac3afbf91b1fb3ce8de/croston-tsb-method-8203847.html
- Babai et al. (2014), intermittent demand estimators and bias adjustment: https://pure.rug.nl/ws/files/173756136/1_s2.0_S0925527314002771_main.pdf

Use public methods, independently authored explanations and compatible dependencies. Review actual library APIs and licenses before including third-party code. Cite sources, not claims of copied implementations.
