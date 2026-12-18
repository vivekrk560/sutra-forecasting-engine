# Architecture

`sutra_forecasting.forecast` is the public orchestration entry point. Configuration resolves calendar
defaults and complete rolling windows. Validation builds per-series histories and audit
records. Numerical functions consume chronological vectors. Each result contains
pandas tables and metadata. The CLI handles input mapping configuration, hashes the
source bytes and writes reports; running either library alone requires no companion package
or network access.
