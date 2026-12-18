# Technical review — Sutra Forecasting Engine

**Date:** 2026-12-18  
**Reviewed revision:** `89843fdb53f64d78421dbfb699d16a62c810a9dd` (main)  
**Reviewer:** ChatGPT, AI-assisted source review independent of the Codex implementation.  
**Disposition:** working v0.1 development milestone; conditionally accepted for private development only. Correct portfolio comparison before public release, and obtain human acceptance.

## Scope and evidence

Reviewed all 34 tracked files at the pinned revision, including source, adapters, tests, CI, requirements, examples and documentation. Compared implementation to SPECIFICATION.md. No employer/customer data were used. No implementation files were changed by this review.

| Verification | Result |
|---|---|
| Hosted GitHub Actions Python 3.11 and 3.12 | Both passed Ruff lint, formatting, mypy, pytest, coverage gate and package build |
| Hosted pytest | 15/15 tests per job, 94.70% source statement coverage (585 statements, 31 missed) |
| Independent local execution | 14/14 committed non-smoothing test functions on Python 3.12.16 / numpy 2.3.5 / pandas 2.2.3; pytest and statsmodels unavailable locally. Import-only stand-ins raised on any attempted smoothing fit. The real smoothing test was skipped locally, not simulated; it passed hosted CI |
| Independent mathematical reference | 100 seeded histories compared Croston, SBA and TSB to weighted-sum recurrences; scale equivariance passed for all three; no dependency on statsmodels in these checks |
| Calendar / immutability | D, W-MON and MS correct H=3 future dates and unique series/target keys; input unchanged |
| Chronological integrity | Independent future mutation preserved earlier-origin forecasts; holdout mutation preserved inner predictions and frozen holdout selection |
| Metrics | Pooled WAPE 20/110 = 18.1818%; zero denominator null; MAE defined; seasonal naive repeats correct phase |
| Staleness regression | February last observation with April cutoff produces STALE warning |

CI evidence: [verified code run](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50271799274); [latest pinned revision workflow](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50272016584). Hosted verification of smoothing is genuine but not an independently reproduced fit in the local audit. No local claim is made about numerical smoothing accuracy beyond code review and hosted smoke test evidence.

## Architecture and numerical assessment

The package exposes typed forecast/config/result interfaces, separates validation, metrics, model registry/adapters, CLI and reports. Fresh model state is instantiated per origin. Seasonal naive respects seasonal phase. Croston/SBA/TSB recurrences implement the documented initialization convention and rate forecast; reference [0,10,0,20], alpha=beta=0.5 gives 7.5, 5.625 and 9.375 respectively. TSB decays only on further observed zero buckets, not on unobserved prediction horizons. Smoothing uses statsmodels with estimated initialization and convergence handling; negative forecasts are clipped and reported. Eligibility is fixed on the initial training prefix, and a failed required fold prevents per-series ranking. Per-series comparable models share target/origin/lead rows. Final holdout is held apart when enough inner folds exist; selection estimates are explicitly optimistic. Forecasting stale history from its last accepted bucket is a documented behavior, not a requirement to fabricate missing observations.

## Additional forecasting-specific findings

### F-01 (high, confirmed): panel scores compare different series populations
`engine._aggregate` merges predictions with selection rows marked COMPARABLE per series/model, then groups by model. A model ineligible on another series contributes no errors or actuals from that series. Individual WAPEs are correctly pooled on their sample, but cross-model panel ranking is not apples-to-apples. The specification requires identical series/origin/target support for comparison.

Reproduction (monthly regular histories, same dates):
- A: [10] * 12
- B: [0,0,100,0,0,100,0,100,0,100,0,100]
- Config: models=("naive","croston"), min_train=4, horizon=2, min_folds=2; default all_eligible strategy.

Observed panel rows, aggregate across leads:

| Model | Forecast decisions | Actual denominator | WAPE |
|---|---:|---:|---:|
| Croston | 8 | 80 | 0.0000 |
| Naive | 16 | 480 | 0.8333 |

Croston is COMPARABLE on A but INELIGIBLE on B because there is only one positive event in the initial prefix. Both models are perfect on the shared A support. The 83 percentage point displayed difference is therefore a coverage artifact rather than evidence of Croston superiority. Do not discard honest diagnostic rows; label them as model-specific support. Add common-support portfolio comparison on exact (series_id, origin_date, target_period, horizon_index) intersections for a declared set of compared models, and expose eligible series count, decision count, denominator, exclusions and coverage for both common and model-specific scopes. If common support is empty, report NOT_COMPARABLE. Show selected-panel coverage relative to total forecasted population; unvalidated fallbacks and all-zero paths currently do not contribute to the COMPARABLE selected-panel merge. Add regression tests verifying this fixture yields identical 0 WAPE for both models on the common A support and no different-support primary rankings.

### F-02 (medium, product-policy decision; reproduced): frozen zero baseline survives demand restart
With [0]*15 + [8,9,10], horizon=3, min_train=3, holdout=True, the engine selects zero on the all-zero inner history, honestly records the poor holdout, then emits future zero forecasts with status FROZEN_ZERO_BASELINE even though the latest permitted actuals are now positive. This is a deliberate, tested frozen-selection convention, not covert leakage. However, a zero forecast after a demonstrable demand restart can be operationally misleading. Owner decision: either maintain strict frozen-model semantics but prominently flag and exclude that status from automatic use, or distinguish frozen holdout evaluation from a new production re-selection/refit after the holdout is scored. Do not retrospectively modify holdout forecasts. Add tests for restart and demand cessation, and document the chosen policy.

### F-03 (low, performance/scale boundary): smoothing and enterprise scaling not locally established
Local single-process smoke on a Poisson synthetic panel, 48 monthly periods per series, H=3, max_folds=4, six baseline/intermittent models only:
- 100 series / 4,800 input rows / 7,200 detail rows: 0.472 seconds.
- 500 series / 24,000 input rows / 36,000 detail rows: 2.464 seconds.
These are one observed run per size in this reviewer environment. No local statsmodels timing, peak memory, enterprise-scale benchmark, or ThinkPad performance claim. Run larger synthetic panels with all real dependencies, report fit failures and resource use; the documented seed-42 sample itself reports 20 convergence failures captured by audit, with forecasts for all 12 series. Examine actual failure reasons before promoting a model default.

## Shared findings

### H-01 (high, confirmed): ambiguous duplicate CSV headers are silently accepted
Both `cli.py` entry points call `pd.read_csv` before the `validation.prepare` uniqueness check. pandas disambiguates repeated column names, hiding the original duplicated header. A malformed demand input is silently interpreted from the first occurrence.

Reproduction (use a temporary directory, not real operational input):
```csv
series_id,period,actual,actual
001,2024-01-01,1,999
001,2024-02-01,2,999
```
The CLI exited 0. EDA reported total 3; the forecasting CLI with `--models naive` emitted forecast 2. Neither reported that there were two actual columns. The expected behavior is a clear nonzero exit and no reports. Validate the original header with a standards-compliant CSV parser before pandas parsing (including UTF-8 BOM handling); test duplicated canonical and mapped names, then valid quoted headers. Preserve zero-padded ID handling.

### H-02 (medium, confirmed; security when CSV is consumed by spreadsheet software): unsanitized text in exported CSV
A synthetic input ID consisting of a harmless formula-shaped string (=1+1) was exported unchanged by `reporting.write_reports`. Spreadsheet products can interpret untrusted string cells as formulas. No malicious payload was used. Add a documented spreadsheet-safe output mode (or reject formula-shaped IDs with a clear error in applicable workflows), preserve canonical IDs in a machine-oriented representation, and add regression tests for formula-shaped or control-prefixed text. Quoting CSV alone is not sufficient. See [OWASP CSV Injection](https://community.owasp.org/attacks/CSV_Injection). Do not open untrusted exports directly in spreadsheet software until the policy is explicit.

### H-03 (medium, confirmed on extreme finite inputs): numeric overflow and inconsistent output
The shared `evaluation.scores` function computes sums and squares directly. With actual = [1e308, 1e308] and forecast = [5e307, 5e307], the mathematically correct WAPE is 0.5 and bias is -0.5, but the implementation reports denominator inf, WAPE 0.0, bias -0.0, RMSE inf. The EDA CLI on two 1e308 observations exited 2 because strict JSON rejected infinity. Forecasting's short-history naive CLI accepted that short input; this does not demonstrate that its metrics are safe on longer inputs. Choose either a documented safe numeric range validated before calculation, or overflow-resistant scaled reductions; explicitly reject unrepresentable derived metrics rather than silently writing nonfinite values. Test zero denominators, near-boundary finite values and extreme data for both APIs and CLIs. Also validate equal-length one-dimensional shape in metric helpers to prevent accidental broadcasting.

### H-04 (medium, release gate): dependency/security and rights diligence remain incomplete
A source snapshot scan found no obvious credential-like tokens or bundled production datasets among the reviewed tracked files; this was not a dedicated secret scanner or complete Git history scan. No vulnerability database scan or dependency-license inventory was run. Current constraints pin core runtime and principal dev packages but not the complete transitive toolchain. CI uses actions/checkout and setup-python version tags, not immutable commit identifiers. Run a dependency audit against the actual fully resolved environment (e.g. [PyPA pip-audit](https://github.com/pypa/pip-audit)), scan all Git history for secrets, review the resolved dependency licenses and notices, and consider immutable action references / a fully reproducible dev lock. These are pending checks, not a claim that known vulnerabilities exist or that dependencies are certified safe. Owner must confirm code ownership, employment/IP obligations and publication rights before choosing a license or changing visibility. No license was added.

## Remediation protocol
1. Codex: implement fixes in small genuine commits, with the issue IDs in test descriptions and a before/after reproduction. Avoid changing scientific conventions without documenting the owner's decision.
2. Run `ruff check .`, `ruff format --check .`, `mypy`, `python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=85`, and `python -m build`; re-run GitHub Actions on both Python versions.
3. Re-run independent numerical and integration review against the new commit. Submit actual logs and explicitly record unavailable checks.
4. Maintainer: review the findings, proposed product semantics, code provenance and licenses. Only the owner can approve a public release. This document is AI-assisted review evidence, not human sign-off, a security certification, or confirmation of eligibility for a specific paid evaluation.
