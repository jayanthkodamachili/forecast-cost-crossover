# ADR-003: Measurement Boundaries and Single-Period Newsvendor Assumptions

## Status
Accepted

## Context
Every offline economic simulation simplifies real warehouse mechanics. Publishing where the model stops being faithful is necessary so teams do not over-extrapolate single-period savings to multi-echelon networks.

## Decision
Document explicitly what this repository can and cannot establish:

### Claims that survive on live retail data
1. **Metric inversion:** Whenever `c_u != c_o`, minimizing RMSE or WAPE is mathematically misaligned with minimizing total underage plus overage cost.
2. **Right-skewed dead-zone shift:** Because retail count demand is right-skewed, the mean sits above the median (`q = 0.50`), shifting the no-gain dead zone above `c_u / c_o = 1.0` (measured here at `c_u / c_o = 1.3`).
3. **SKU-level regression inside a winning catalog:** Even when catalog cost drops `28.33%`, `13` of `120` SKUs (mostly `steady_staple`) lose money under empirical quantile targeting.

### Claims this repository deliberately cannot measure offline
1. **Multi-period inventory carryover:** Single-period newsvendor accounting prices every excess unit as an immediate overage charge `c_o`. Non-perishable goods carry over to the next day, reducing effective `c_o` to daily holding plus obsolescence risk.
2. **Minimum order quantities (MOQ) and pallet rounding:** Real replenishment rounds orders to case packs or truckload brackets, which can absorb small quantile shifts.
3. **Dynamic markdown recovery:** Perishable overstock is often salvaged at a discount rather than written off at fixed `c_o`.

## Consequences
- All unit costs and ratio overrides live in `config/default_policy.yaml`.
- Multi-period closed-loop `(R, S)` carry-over with stockout censoring is handled separately in `stockout-censored-demand`.
