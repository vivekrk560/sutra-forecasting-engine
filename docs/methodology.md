# Methodology

An expanding training prefix ends before each test window. The default step equals the
forecast horizon; a smaller step permits repeated calendar targets from different
origins, so pooled errors represent forecast decisions. MAE is total absolute error
divided by decision count. WAPE divides the same numerator by total actual demand.
Signed bias divides forecast minus actual by total actual demand. WAPE and bias are
undefined for a zero actual denominator. Panel WAPE pools errors and actuals.

Models must be eligible on the first evaluated fold and complete every required fold
to qualify for ranking. Rank by WAPE, or MAE for a zero denominator. Ties within the
configured absolute tolerance use the preference list. By default all eligible
models compete; demand-pattern routing uses ADI and population CV squared from the
initial prefix and retains intermittent models for intermittent and lumpy series.

Naive repeats the final observation. Seasonal naive repeats a full trailing season.
Trailing mean repeats a recent arithmetic average. SES, additive Holt and additive
Holt-Winters use statsmodels with estimated initialization and optimized fitting.
Croston initializes positive size at the first event and interval at the first
event's one-based index; SBA applies a factor of 1 minus half alpha. TSB initializes
occurrence probability at the reciprocal of that index and updates it each observed
bucket. All intermittent models predict constant per-bucket rates. Nonnegative clipping
is applied in evaluation and final forecasting and its count is exported on final
forecasts.

Optional holdout reserves the last H buckets before model selection when enough inner
folds exist. The frozen model is tested at the holdout origin then refit on all
permitted observations. Final refit tries the next ranked model if necessary,
and naive is the explicit unvalidated fallback. Forecast dates begin immediately
after each series' last accepted bucket, including stale series. Ranking folds
estimate selected-model performance optimistically. Intervals, regressors, and
hierarchical reconciliation are outside this development milestone.

## References

- Hyndman and Athanasopoulos, [Forecasting: Principles and Practice](https://otexts.com/fpp3/).
- Syntetos, Boylan and Croston, [On the categorization of demand patterns](https://doi.org/10.1057/palgrave.jors.2601841).
- Babai et al., [Intermittent demand forecasting in the presence of obsolescence](https://pure.rug.nl/ws/files/173756136/1_s2.0_S0925527314002771_main.pdf).

## Portfolio comparison

`panel_common` compares the declared `models` on the intersection of exact series,
training-origin, target-period and lead keys. Fewer than two models or empty shared
support yields NOT_COMPARABLE. `panel_model_specific` keeps each candidate's available
diagnostics, which may cover a different population. `selected_panel` pools one
validated selected model per eligible series. Series coverage uses all forecasted
series as its denominator, including all-zero and unvalidated forecasts. Decision
coverage uses the union of comparable historical decisions across configured models.

## Demand restart and the frozen holdout

The owner approved production re-selection for a series that was all-zero in the
inner history and showed positive demand in the reserved holdout. The holdout still
scores the frozen zero model at its original origin. The production engine then
re-selects using all permitted observations with fresh expanding windows. Production
selection rows have `selection_stage=PRODUCTION_RESELECTION` and are excluded from
historical portfolio comparisons. The final forecast status distinguishes a validated
production re-selection from an unvalidated restart fallback.

The alternative considered was to retain the frozen zero model and exclude its future
forecasts from automatic use. Demand cessation keeps the original frozen-holdout path.
