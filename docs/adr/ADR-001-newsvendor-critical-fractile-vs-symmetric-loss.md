# ADR-001: Newsvendor Critical Fractile vs. Symmetric Forecast Loss

## Status
Accepted

## Context
Retail forecasting teams routinely benchmark models using RMSE or WAPE (volume-weighted MAPE). Both metrics are symmetric: over-forecasting by 10 units and under-forecasting by 10 units carry identical penalty. In retail operations, unit underage cost (`c_u`, lost gross margin plus goodwill) and unit overage cost (`c_o`, holding or perishable spoilage) rarely match.

## Decision
Calibrate a residual-shifted quantile forecaster on top of the exact same seasonal/lag/promo ridge mean model, targeting each SKU's newsvendor critical fractile `q* = clip(c_u / (c_u + c_o), min_q, max_q)` computed from training-only SQL economics (`sql/sku_cost_matrix.sql`). Evaluate both policies on symmetric error (RMSE, WAPE) and asymmetric total dollar cost side by side.

## Alternatives Considered
- **Selecting models by minimum WAPE:** Rejected because on the mixed 72,000-row catalog, Newsvendor `Q*` is `+16.79 pp` worse on WAPE (`58.59%` vs. `41.80%`) and `+5.1724` worse on RMSE (`18.6592` vs. `13.4868`) while reducing total inventory cost by `$373,747.25` (`28.33%`).
- **Unclipped empirical quantiles (`0` to `1`):** Rejected because extreme cost ratios push `q*` into sparse tail observations; clipping inside `[0.08, 0.96]` in `config/default_policy.yaml` prevents tail instability.

## Consequences
- High-margin SKUs shift above the mean; perishable SKUs (`c_o > c_u`) shift below the mean.
- On right-skewed Gamma-Poisson demand, the dead zone where quantile targeting barely breaks even shifts from `c_u / c_o = 1.0` to `c_u / c_o = 1.3` (`0.24%` net gain, `54` of `120` SKUs losing).
