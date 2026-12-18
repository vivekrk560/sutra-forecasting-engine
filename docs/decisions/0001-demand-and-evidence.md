# Nonnegative demand and historical evidence

The engines use regular nonnegative demand so sums are meaningful WAPE denominators.
A zero actual total makes normalized metrics undefined. Missing interior buckets are
treated as data-quality issues by default and can be imputed only on explicit request.
Stale histories retain their own origin. Historical evidence derives from chronological
folds with documented model eligibility, and selecting a winner on those folds can
introduce optimism.
