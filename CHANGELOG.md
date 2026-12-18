# Changelog

## 0.1.0.dev0

- Added the forecast API, command-line reports and synthetic monthly examples.
- Added strict validation, explicit gap imputation and cutoff/staleness audit records.
- Added rolling-origin evidence, numerical tests, integration tests and a CI matrix.

### Technical review rectifications

- Reject ambiguous CSV headers and unrepresentable numerical inputs or metrics.
- Add an opt-in spreadsheet export mode and keep canonical CSV as the default.
- Add release audit workflows and pin CI action revisions.
- Compare portfolio models on common support and re-select after a holdout demand restart.
