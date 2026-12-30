# AI assistance

## 2026-12-18

Codex implemented package metadata, input validation, statistical methods, public APIs,
rolling-origin evaluation, reports, examples, numerical and end-to-end tests,
documentation and the GitHub Actions workflow. Production data was not used.
Maintainer review is pending.

### Verification

- Python 3.11 and installed runtime versions in `constraints.txt`.
- `python -m pytest --assert=plain -o pythonpath= -q` ran **15 tests successfully**.
  The local fallback used pytest 5.3.5 from Anaconda, copied to a temporary workspace
  directory, and a temporary compatibility shim for its `py` module's lazy loader.
  Assertion rewriting and plugin autoload were disabled for that fallback.
- A second run invoked all test functions with Python's standard-library `trace`
  module and compared executed lines with its executable-line map: **659/706 (93.3%)**.
  This is a line-trace measurement, with the pytest-cov gate configured for CI.
- Built a wheel and source archive directly with the setuptools build backend. Installed
  the wheel into an isolated target without downloading dependencies and ran the CLI
  with the locally installed runtime dependencies.
- Seed 42 installed-wheel CLI demo with cutoff 2024-12-01: 12 forecasted histories and 36 future rows, 1 stale history, 11 scored holdouts and 1 unavailable holdout. 20 convergence failures were audited during comparison; all series received forecasts.
- Ruff, mypy, pytest-cov, the `build` frontend, and Python 3.12 were unavailable
  for local verification. The package installer had no matching dev-tool artifacts.
  Hosted CI results must be verified separately.

### Hosted verification

Codex inspected the first hosted job logs, corrected lint and mypy findings,
and applied the Ruff formatter changes reported by CI. The final code check
passed both Python 3.11 and 3.12, including Ruff lint, Ruff format, mypy,
pytest with pytest-cov, and the `build` frontend. Each job ran 15 tests
with 95% source coverage.

[GitHub Actions run](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50271799274)

## 2026-12-18 technical review rectification

Codex read and preserved the separate technical review and specification. Codex
implemented and tested data validation, export and numerical fixes,
shared-support portfolio comparison and the owner-approved restart policy,
and the release audit workflow. Implementation and synthetic verification
were AI-assisted. Maintainer review and release approval remain pending.

Hosted Python 3.11 and 3.12 passed all quality gates with 22 tests and
95% reported coverage in each job. Hosted dependency and history audits passed
after updating the bootstrap tools. Before-and-after reproductions, exact runs,
audit scope and remaining release decisions are in the
[technical review resolution](docs/technical_review_resolution.md).

## 2026-12-30 portfolio documentation and licensing

ChatGPT updated the public README, including architecture, verified historical
quality metrics and reproducible plotting examples. The owner confirmed his
copyright and publication rights and authorized the custom evaluation license.
ChatGPT prepared the license text, updated documentation and package metadata.
The license has not been independently reviewed by legal counsel; no new
numerical verification or local build is claimed for these documentation and
metadata changes. Hosted workflows provide subsequent verification evidence.
