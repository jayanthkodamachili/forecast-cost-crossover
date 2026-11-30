# Changelog

All notable engineering milestones, measured benchmarks, and findings during
the build of `forecast-cost-crossover`.

## [1.0.0] - 2026-12-01
### Added
- Committed SVG hero banner (`docs/banner.svg`), light-background architecture
  diagram (`docs/architecture.svg`), 1280x640 OpenGraph social preview
  (`assets/social-preview.png`), crossover overview chart, and terminal replay
  GIF/MP4 (`docs/video/demo.gif`, `docs/video/demo.mp4`).
- Zero-CDN interactive GitHub Pages explorer (`docs/index.html`) embedding
  measured experiment JSONs.
- Three Architectural Decision Records (`docs/adr/ADR-001` through `ADR-003`).

### Verified
- Full offline verification (`make verify`) passing with 73 tests, 98.91% line
  coverage, and 14/14 anchored README metrics verified against `docs/metrics.json`.

## [0.3.0] - 2026-12-01
### Added
- Strict README-level receipts checker (`tools/collect_metrics.py`,
  `tools/check_numbers.py`, `tools/check_repo_hygiene.py`) and multi-Python CI
  workflow (`.github/workflows/ci.yml`).

## [0.2.0] - 2026-12-01
### Added
- 73 property tests achieving 98.91% line coverage.
- Three deterministic experiments revealing:
  - Exp1: Newsvendor `Q*` scores +16.79 pp worse on WAPE and +5.1724 worse on
    RMSE while saving $373,747.25 (28.33% lower total cost).
  - Exp2: Right-skewed demand shifts the no-gain dead zone from `c_u/c_o = 1.0`
    up to `c_u/c_o = 1.3`, where net savings drop to 0.24% ($784.75) and 54 of
    120 SKUs lose money.
  - Exp3: On mixed economics, 13 of 120 SKUs lose money (10 of 30 in
    `steady_staple`), while `high_margin_volatile` ($288,737.67) and
    `perishable_high_holding` ($78,965.71) drive 98.4% of savings.

## [0.1.0] - 2026-12-01
### Added
- Initial scaffold, `config/default_policy.yaml`, PostgreSQL/SQLite3 ANSI SQL
  cost matrix, 72,000-row multi-archetype demand catalog, dual forecasters,
  evaluator, and diagnostic CLI.
