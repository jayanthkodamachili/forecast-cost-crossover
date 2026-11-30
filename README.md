<p align="center">
  <img src="docs/banner.svg" alt="forecast-cost-crossover banner" width="100%">
</p>

<p align="center">
  <a href="https://github.com/jayanthkodamachili/forecast-cost-crossover/actions/workflows/ci.yml"><img src="https://github.com/jayanthkodamachili/forecast-cost-crossover/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://jayanthkodamachili.github.io/forecast-cost-crossover/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-1f6feb" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-38bdf8" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-73%20passed-34d399" alt="Tests">
  <img src="https://img.shields.io/badge/coverage-98.91%25-34d399" alt="Coverage">
  <img src="https://img.shields.io/badge/license-MIT-94a3b8" alt="License: MIT">
</p>

<p align="center">
  <strong>Auditing when a higher-WAPE, higher-RMSE newsvendor quantile model beats a lower-error symmetric point forecast on total holding plus stockout dollars.</strong>
</p>

<p align="center">
  <a href="https://jayanthkodamachili.github.io/forecast-cost-crossover/">Interactive GitHub Pages Explorer</a> &middot;
  <a href="docs/adr/">Architecture ADRs</a> &middot;
  <a href="docs/metrics.json">Experiment Receipts</a>
</p>

## The Impossibility

**A symmetric forecast accuracy metric like MAPE or RMSE weights an over-forecast and an under-forecast identically, so it cannot tell whether a more accurate model actually lowers total inventory holding plus stockout cost.**

Three questions this repository answers that a standard accuracy leaderboard cannot:

1. How much worse can a newsvendor quantile model look on WAPE and RMSE while cutting total inventory cost by nearly a third?
2. Because retail count demand is right-skewed, at what exact underage-to-overage ratio (`c_u / c_o`) does the no-gain dead zone actually sit?
3. Across four retail economic archetypes, which SKUs lose money under quantile targeting even when the catalog total wins?

## The Uncomfortable Numbers

- **At `c_u / c_o = 1.3`, quantile targeting loses money on 54 of 120 SKUs** and produces just 0.24% net savings ($784.75 on $333,044.01), because right-skewed demand places the mean near the 56.5th percentile rather than the 50th.
- **Even on the winning mixed catalog, quantile targeting loses on 13 of 120 SKUs** (including 10 of 30 `steady_staple` SKUs where total gain across all 30 SKUs is only $536.00).
- **The winning quantile model looks terrible on symmetric error metrics:** +16.79 pp worse on WAPE (58.59% vs. 41.80%) and +5.1724 worse on RMSE (18.6592 vs. 13.4868), yet it delivers **$373,747.25 net savings** (28.33% lower total cost).

Every figure in this document is backed by **73 tests**, **98.91% line coverage**, and deterministic offline experiments re-measured and verified directly against `README.md` by `make verify` in CI.

## Quickstart

Prerequisites: Python 3.11+ (`numpy`, `pandas`, `scipy`, `PyYAML`; zero API keys, zero network calls).

```bash
git clone https://github.com/jayanthkodamachili/forecast-cost-crossover.git
cd forecast-cost-crossover
python3 -m pip install -e .

# Produce the headline comparison table offline
PYTHONPATH=src python3 -m forecast_cost_crossover.cli compare --policy config/default_policy.yaml

# Run full offline verification (hygiene + lint + 73 tests + receipts check)
make verify
```

## 1. The WAPE and RMSE Paradox on 72,000 Retail Rows

Holding the feature set constant (seasonal harmonics, lag-7, rolling-14, promo indicator) across 120 SKUs over 600 days (72,000 rows), Experiment 1 compares an L2-regularized mean forecast against a training-residual-calibrated newsvendor quantile forecast (`q* = c_u / (c_u + c_o)`).

| Metric (180-Day Test Horizon) | Symmetric Mean | Newsvendor Q* | Delta |
| :--- | ---: | ---: | ---: |
| RMSE (symmetric) | 13.4868 | 18.6592 | +5.1724 worse |
| WAPE % (symmetric) | 41.80% | 58.59% | +16.79 pp worse |
| Underage Cost ($) | $923,982.55 | $462,873.68 | -$461,108.87 |
| Overage Cost ($) | $395,381.22 | $482,742.84 | +$87,361.62 |
| **Total Inventory Cost ($)** | **$1,319,363.77** | **$945,616.52** | **-$373,747.25 (28.33%)** |

**What it costs vs. what it buys:** Newsvendor `Q*` accepts +16.79 pp higher WAPE and +$87,361.62 in overage cost to eliminate $461,108.87 in stockout penalties, netting $373,747.25 in savings. See [ADR-001](docs/adr/ADR-001-newsvendor-critical-fractile-vs-symmetric-loss.md).

## 2. The Right-Skewed Dead Zone at `c_u / c_o = 1.3`

Textbooks imply symmetric cost (`c_u / c_o = 1.0`) is where mean and quantile forecasts tie. Sweeping ten uniform cost ratios from `0.4` (perishable) to `8.0` (high-margin retail) proves otherwise: because Gamma-Poisson retail demand is right-skewed, the mean sits above the median. At `c_u / c_o = 1.0`, the median already beats the mean by 1.66%. The true dead zone shifts upward to `c_u / c_o = 1.3` (`q* = 0.5652`), where 54 of 120 SKUs lose money.

| Cost Ratio (`c_u / c_o`) | Critical Fractile (`q*`) | Symmetric Cost ($) | Quantile Cost ($) | Net Savings (%) | Losing SKUs |
| :---: | :---: | ---: | ---: | ---: | :---: |
| 0.4 | 0.2857 | $203,506.04 | $156,002.96 | 23.34% | 1 / 120 |
| 0.7 | 0.4118 | $246,685.36 | $228,068.59 | 7.55% | 9 / 120 |
| 1.0 | 0.5000 | $289,864.68 | $285,051.97 | 1.66% | 32 / 120 |
| 1.2 | 0.5455 | $318,650.90 | $317,431.84 | 0.38% | 48 / 120 |
| **1.3 (Dead Zone)** | **0.5652** | **$333,044.01** | **$332,259.26** | **0.24%** | **54 / 120** |
| 1.4 | 0.5833 | $347,437.11 | $346,486.30 | 0.27% | 49 / 120 |
| 2.0 | 0.6667 | $433,795.76 | $419,895.76 | 3.20% | 27 / 120 |
| 4.0 | 0.8000 | $721,657.90 | $583,930.21 | 19.08% | 2 / 120 |
| 8.0 | 0.8889 | $1,297,382.20 | $768,115.40 | 40.79% | 0 / 120 |

## 3. Archetype Concentration: Where Quantile Targeting Pays Off

| Economic Archetype | SKUs | Symmetric Cost ($) | Quantile Cost ($) | Net Savings ($) | Losing SKUs |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `high_margin_volatile` | 36 | $865,053.43 | $576,315.76 | $288,737.67 | 0 / 36 |
| `perishable_high_holding` | 30 | $298,848.77 | $219,883.06 | $78,965.71 | 0 / 30 |
| `long_tail_lumpy` | 24 | $63,298.19 | $57,790.32 | $5,507.87 | 3 / 24 |
| `steady_staple` | 30 | $92,163.36 | $91,627.36 | $536.00 | 10 / 30 |

`high_margin_volatile` ($288,737.67) and `perishable_high_holding` ($78,965.71) produce 98.4% of total savings with zero losing SKUs, while 10 of 30 `steady_staple` SKUs lose money.

## Bugs and Surprises the Measurement Found

1. **The shifted dead zone (`1.3`, not `1.0`):** Initial intuition predicted the crossover trough at `c_u / c_o = 1.0`. Running Experiment 2 revealed that right-skewed Gamma-Poisson demand shifts the mean above the median, moving the trough to `1.3` where 54 of 120 SKUs lose.
2. **Intercept shrinkage hazard in Ridge regression:** Penalizing the intercept column `reg[0, 0]` biases baseline demand downward on high-volume SKUs. Setting `reg[0, 0] = 0.0` preserved unbiased means; pinned by `test_fit_ridge_does_not_shrink_intercept_under_large_alpha`.

## Architecture

<img src="docs/architecture.svg" alt="forecast-cost-crossover architecture diagram" width="100%" />

```mermaid-source
flowchart LR
    A[Multi-Archetype Catalog\n72,000 SKU-days] --> B[ANSI SQL Cost Matrix\nsql/sku_cost_matrix.sql]
    B --> C[Dual Forecasters\nRidge Mean vs. Q* Residual]
    C --> D[Asymmetric Evaluator\nWAPE/RMSE vs. Cost Dollars]
    D --> E[Receipts & CI Gate\nREADME-strict Verification]
```

## Evidence

### Crossover Curve and Archetype Savings Chart

Generated directly from `docs/metrics.json` and `docs/experiments/*.json` by `tools/render_diagrams.py`:

<img src="docs/screenshots/crossover_overview.png" alt="Cost ratio crossover curve and archetype savings" width="100%" />

### Terminal Replay

Captured from live CLI stdout by `tools/record_demo.py` (see [docs/video/manifest.json](docs/video/manifest.json) and [docs/video/demo.mp4](docs/video/demo.mp4)):

<img src="docs/video/demo.gif" alt="CLI terminal replay showing mixed catalog and ratio 1.3 dead zone" width="100%" />

## What This Cannot Measure

Per [ADR-003](docs/adr/ADR-003-measurement-boundaries-and-single-period-assumptions.md), this single-period newsvendor audit intentionally excludes multi-period inventory carryover for non-perishables, minimum order quantities (MOQ) / pallet rounding, and dynamic end-of-day markdown salvage recovery.

## Layout, Exit Codes, and Reproduction

- `0` (`EXIT_QUANTILE_WINS`): Newsvendor quantile policy lowered total inventory cost.
- `2` (`EXIT_SYMMETRIC_WINS`): Symmetric mean tied or beat quantile policy.
- `1` (`EXIT_RUNTIME_ERROR`): Validation or policy error.

Run `make verify` to execute `hygiene`, `lint`, `test` (73 tests, 98.91% line coverage), and `receipts` (matching short anchor phrases directly against `README.md`).

## Tech Stack and ADRs

| Technology | Role | Why Chosen Here |
| :--- | :--- | :--- |
| **Python 3.11 + NumPy + Pandas** | Demand simulation, closed-form ridge regression, empirical quantile calibration | Keeps the mean vs. quantile comparison controlled on identical features with zero randomness drift |
| **ANSI Window SQL + SQLite3** | `sql/schema.sql`, `sql/sku_cost_matrix.sql` | Computes training-only ABC-XYZ tiers and critical fractiles offline with PostgreSQL-compatible window SQL |
| **PyYAML + Docker + Bash + Makefile** | `config/default_policy.yaml`, `Dockerfile`, `scripts/run_crossover.sh` | Externalizes every economic ratio and guarantees one-command `make verify` reproducibility |
| **GitHub Actions + GitHub Pages** | Multi-Python CI matrix and zero-CDN `docs/index.html` explorer | Re-measures every figure on push and provides interactive dead-zone exploration in-browser |

- [ADR-001: Newsvendor Critical Fractile vs. Symmetric Forecast Loss](docs/adr/ADR-001-newsvendor-critical-fractile-vs-symmetric-loss.md)
- [ADR-002: ANSI SQL Cost Matrix and Closed-Form Ridge Residual Calibration](docs/adr/ADR-002-sql-cost-matrix-and-offline-quantile-trees.md)
- [ADR-003: Measurement Boundaries and Single-Period Newsvendor Assumptions](docs/adr/ADR-003-measurement-boundaries-and-single-period-assumptions.md)

## The Pivot and Future Work

**Intentionally out of scope (The Pivot):** Multi-echelon carry-over inventory and case-pack MOQ rounding are out of scope in v1. Trigger condition: ERP case-pack master data and warehouse transfer lead times becoming available.

Next steps for v2:
- **Dead-zone gating:** Keep symmetric point forecasts for SKUs whose `c_u / c_o` falls in `[1.1, 1.5]` and apply quantile targeting outside that band.
- **First metric to watch:** Weekly underage-plus-overage dollars per ABC tier alongside WAPE; if WAPE improves while stockout dollars rise, verify that forecasting teams are not optimizing symmetric loss on high-margin SKUs.
