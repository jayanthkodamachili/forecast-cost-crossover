# ADR-002: ANSI SQL Cost Matrix and Closed-Form Ridge Residual Calibration

## Status
Accepted

## Context
Demonstrating the symmetric-vs-asymmetric crossover cleanly requires holding the feature representation constant so cost differences come strictly from the decision objective rather than from a more complex model architecture.

## Decision
This is a deliberate boring choice:
1. Compute training-only ABC-XYZ tiers and critical fractiles in PostgreSQL-compatible ANSI window SQL (`sql/sku_cost_matrix.sql`) executed offline via Python's built-in `sqlite3`.
2. Fit a closed-form L2-regularized linear model (`fit_ridge` in `src/forecast_cost_crossover/models.py`, without shrinking the intercept) for the symmetric mean forecast, and add each SKU's empirical `q*` training residual quantile for the asymmetric forecast.

## Alternatives Considered
- **Comparing two different model families (e.g., ARIMA vs. LightGBM):** Rejected because architectural differences would confound whether savings came from better feature extraction or from asymmetric quantile targeting.
- **Requiring a live PostgreSQL instance:** Rejected to keep `make verify` zero-setup and deterministic offline.

## Consequences
- Any reviewer reproduces every figure in seconds with zero network calls or database setup.
- Ridge intercept invariance is explicitly pinned by `test_fit_ridge_does_not_shrink_intercept_under_large_alpha`.
