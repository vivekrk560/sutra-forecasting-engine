# Data contract

Supply a long pandas DataFrame or CSV with string `series_id`, ISO date-only string
`period` (YYYY-MM-DD) and finite numeric `actual` greater than or equal to zero.
Use `series_column`, `period_column` and `actual_column` in configuration for input
mapping. The CLI preserves leading zeroes in identifiers. Periods are bucket starts
on D, W-MON (Monday) or MS (first of month). Duplicate series/period keys and invalid
values are reported against their series. An empty input or absent required columns
fail the run. The engine preserves input values and orders accepted periods by date.

A declared cutoff is inclusive. Valid dates after the cutoff are excluded and counted.
Within the permitted series span, the default strict policy excludes gapped histories.
Use `gap_policy="fill_zero"` only when an absent bucket means zero demand. Every imputed
bucket contributes to metrics and is counted in the audit.

A series is stale if its next expected bucket falls on or before the declared cutoff.
Staleness is an audit flag and does not add unobserved buckets at the end of the history.
Without a cutoff, there is no external as-of date and staleness is not assessed.

## CSV headers and spreadsheet export

The CLI validates the original UTF-8 CSV header before applying pandas parsing.
Duplicate names are rejected, including duplicated mapped names. An optional UTF-8
BOM and quoted headers are supported.

Canonical CSV is the default and preserves exact series IDs. Use `--spreadsheet-safe`
for human-facing copies. It quotes every field and prefixes potentially formula-like
or control-prefixed strings with `text: `. This presentation mode changes affected
CSV text cells only. Use canonical CSV or the Python API for joins and round trips.
Spreadsheet behavior varies, including after saving or re-exporting a file.

Accepted actual values are at most `1e150` demand units per bucket. An over-limit
observation in permitted history stops the run with an explicit range error before
reports are written. This bound leaves headroom for variation and smoothing calculations.
Error helpers reject nonfinite results and incompatible vector shapes. RMSE scales
errors before squaring. WAPE and signed bias remain undefined with a zero actual total.
