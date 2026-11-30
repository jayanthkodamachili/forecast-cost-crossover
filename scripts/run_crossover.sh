#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src"

POLICY="${1:-${REPO_ROOT}/config/default_policy.yaml}"

echo "[forecast-cost-crossover] Auditing symmetric RMSE vs. asymmetric newsvendor quantile cost..."
python3 -m forecast_cost_crossover.cli compare --policy "${POLICY}"
