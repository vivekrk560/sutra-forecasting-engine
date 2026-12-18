# Technical review rectification

The original review is preserved in TECHNICAL_REVIEW.md.

## Reproductions and changes

- H-01. A duplicated demand header previously passed through pandas' name
  disambiguation. The CLI now rejects it before parsing the panel or writing reports.
  Regressions exercise canonical and mapped names, quoted headers, a BOM and padded IDs.
- H-02. Formula-shaped input text was previously written verbatim in every mode.
  Regression coverage checks the opt-in spreadsheet representation for formula-shaped,
  control-prefixed and compatibility-character strings. Canonical CSV and the API
  continue to preserve IDs. Rejecting formula-shaped inputs or changing the default
  export would alter the data contract and has not been adopted.
- H-03. Unrepresentable metric reductions previously produced infinities or misleading
  ratios. The engine now explicitly rejects actuals above the documented per-bucket
  limit and rejects metrics that overflow, with scaled RMSE for finite large errors.
  Tests cover API and CLI boundary behavior, zero denominators, and vector shape.
- F-01. The original portfolio comparison mixed different supported populations.
  The regression covers the review fixture on shared support. Naive and Croston both
  score WAPE 0 over eight decisions with actual denominator 80. The fixture's broader
  naive diagnostic has 16 decisions, actual denominator 380, and absolute error 500.
  A no-overlap fixture reports NOT_COMPARABLE. Selected coverage includes unvalidated
  forecasts in its population denominator.
- F-02. The owner approved production re-selection for a demand restart after a
  frozen-zero holdout. The restart fixture still scores the frozen zero model with
  holdout MAE 9 and WAPE 1. Production re-selection forecasts 10 per bucket and
  reports its own selection stage. A cessation regression verifies the frozen
  holdout remains intact and the final forecast follows the recent observations.

## Verification

Hosted Python 3.11 and 3.12 each passed Ruff lint, Ruff format check, mypy,
pytest with the 85% coverage gate, and source archive and wheel builds.
Each job ran 22 tests with 95% reported coverage
(675 statements, 32 missed). A separate local run used Python 3.11
and the existing pytest compatibility environment. An independent calculation
using `math.fsum` and `math.hypot` matched 150 seeded metric fixtures per engine,
with scales from 1e-145 through 1e145. The seed 42 CLI demo was regenerated under
`artifacts/review-demo`.

[Quality gates and logs](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50276447187)

## H-04 release evidence

Initial dependency scans found six advisories in the bundled pip versions and two
in setuptools on Python 3.11. After pinning pip 26.2.1 and setuptools 84.1.0,
pip-audit reported no known vulnerabilities across 28 resolved third-party packages
on each Python version. Gitleaks scanned 10 reachable commits with redaction and
reported no leaks. Both Actions references are pinned to immutable revisions.

Hosted jobs logged resolved license metadata and declared notices. Runtime
metadata showed BSD, MIT and Apache terms, including dual-license metadata for
python-dateutil. Local wheel inventories confirmed notice files for NumPy and
pandas plus SciPy, statsmodels, patsy and packaging.
The dev inventory includes MPL-2.0 pathspec. These are metadata and notice checks.
Distribution-specific bundled components and legal compatibility still need
maintainer review before release. Runtime and principal dev versions are constrained.
The workflow audits the fully resolved environment each time, with a hash-locked
transitive toolchain left as a separate reproducibility decision. Ownership and
publication rights are pending maintainer confirmation. The project license and
repository visibility are unchanged.

[Release audit and logs](https://github.com/vivekrk560/sutra-forecasting-engine/actions/runs/50276447387)
