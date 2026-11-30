"""Experiment 1: Symmetric RMSE/WAPE vs. Asymmetric Newsvendor Cost Paradox."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_cost_crossover.cli import run_crossover_audit

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp1_mape_vs_cost_paradox.json"


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    sym, qnt, diag = run_crossover_audit(policy)

    payload = {
        "experiment": "exp1_mape_vs_cost_paradox",
        "rows_total": diag["rows_total"],
        "test_rows": diag["test_rows"],
        "total_skus": diag["total_skus"],
        "skus_where_quantile_lost": diag["skus_where_quantile_lost"],
        "symmetric": {
            "rmse": sym.rmse,
            "wape_pct": sym.wape_pct,
            "mae": sym.mae,
            "underage_cost_usd": sym.underage_cost_usd,
            "overage_cost_usd": sym.overage_cost_usd,
            "total_cost_usd": sym.total_cost_usd,
        },
        "quantile": {
            "rmse": qnt.rmse,
            "wape_pct": qnt.wape_pct,
            "mae": qnt.mae,
            "underage_cost_usd": qnt.underage_cost_usd,
            "overage_cost_usd": qnt.overage_cost_usd,
            "total_cost_usd": qnt.total_cost_usd,
        },
        "deltas": {
            "rmse_delta": round(qnt.rmse - sym.rmse, 4),
            "wape_delta_pp": round(qnt.wape_pct - sym.wape_pct, 2),
            "underage_cost_delta_usd": round(qnt.underage_cost_usd - sym.underage_cost_usd, 2),
            "overage_cost_delta_usd": round(qnt.overage_cost_usd - sym.overage_cost_usd, 2),
            "net_cost_savings_usd": round(sym.total_cost_usd - qnt.total_cost_usd, 2),
            "cost_reduction_pct": round(
                100.0 * (sym.total_cost_usd - qnt.total_cost_usd) / sym.total_cost_usd, 2
            ),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_experiment()["deltas"], indent=2))
