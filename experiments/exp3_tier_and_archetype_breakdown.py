"""Experiment 3: ABC tier and economic archetype breakdown of quantile ROI."""

from __future__ import annotations

import json
from pathlib import Path

from forecast_cost_crossover.cli import run_crossover_audit

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "experiments" / "exp3_tier_and_archetype_breakdown.json"


def run_experiment(policy_path: Path | None = None) -> dict[str, object]:
    policy = policy_path or (REPO_ROOT / "config" / "default_policy.yaml")
    sym, qnt, _ = run_crossover_audit(policy)

    merged = sym.per_sku.merge(
        qnt.per_sku[["sku_id", "underage_cost_usd", "overage_cost_usd", "total_cost_usd"]],
        on="sku_id",
        suffixes=("_sym", "_qnt"),
    )
    merged["net_savings_usd"] = merged["total_cost_usd_sym"] - merged["total_cost_usd_qnt"]

    by_abc: list[dict[str, object]] = []
    for tier, grp in merged.groupby("abc_tier", sort=True):
        by_abc.append(
            {
                "abc_tier": str(tier),
                "sku_count": int(len(grp)),
                "sym_cost_usd": round(float(grp["total_cost_usd_sym"].sum()), 2),
                "qnt_cost_usd": round(float(grp["total_cost_usd_qnt"].sum()), 2),
                "net_savings_usd": round(float(grp["net_savings_usd"].sum()), 2),
                "losing_skus": int((grp["net_savings_usd"] < 0.0).sum()),
            }
        )

    by_arch: list[dict[str, object]] = []
    for arch, grp in merged.groupby("archetype", sort=True):
        by_arch.append(
            {
                "archetype": str(arch),
                "sku_count": int(len(grp)),
                "sym_cost_usd": round(float(grp["total_cost_usd_sym"].sum()), 2),
                "qnt_cost_usd": round(float(grp["total_cost_usd_qnt"].sum()), 2),
                "net_savings_usd": round(float(grp["net_savings_usd"].sum()), 2),
                "losing_skus": int((grp["net_savings_usd"] < 0.0).sum()),
            }
        )

    payload = {
        "experiment": "exp3_tier_and_archetype_breakdown",
        "total_skus": int(len(merged)),
        "losing_skus_total": int((merged["net_savings_usd"] < 0.0).sum()),
        "by_abc_tier": by_abc,
        "by_archetype": by_arch,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
