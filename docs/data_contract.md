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
