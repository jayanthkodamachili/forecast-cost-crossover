"""Experiment 2: Sweep c_u / c_o from 0.4 to 8.0 to map the skewed dead zone."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_cost_crossover.cli import run_crossover_audit

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp2_cost_ratio_crossover.json"
RATIO_GRID = (0.4, 0.7, 1.0, 1.2, 1.3, 1.4, 1.6, 2.0, 4.0, 8.0)


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    rows: list[dict[str, object]] = []

    for ratio in RATIO_GRID:
        sym, qnt, diag = run_crossover_audit(policy, cost_ratio=ratio)
        savings = round(sym.total_cost_usd - qnt.total_cost_usd, 2)
        rows.append(
            {
                "cost_ratio": ratio,
                "critical_fractile": round(ratio / (ratio + 1.0), 4),
                "sym_rmse": sym.rmse,
                "qnt_rmse": qnt.rmse,
                "sym_total_cost_usd": sym.total_cost_usd,
                "qnt_total_cost_usd": qnt.total_cost_usd,
                "net_cost_savings_usd": savings,
                "savings_pct": round(100.0 * savings / sym.total_cost_usd, 2),
                "skus_where_quantile_lost": diag["skus_where_quantile_lost"],
            }
        )

    dead_zone = min(rows, key=lambda r: float(r["net_cost_savings_usd"]))
    payload = {
        "experiment": "exp2_cost_ratio_crossover",
        "ratios_evaluated": len(rows),
        "dead_zone_ratio": dead_zone["cost_ratio"],
        "dead_zone_savings_usd": dead_zone["net_cost_savings_usd"],
        "dead_zone_savings_pct": dead_zone["savings_pct"],
        "dead_zone_losing_skus": dead_zone["skus_where_quantile_lost"],
        "sweep": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
