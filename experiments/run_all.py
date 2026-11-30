"""Run all three deterministic experiments and print a compact summary."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from experiments import (  # noqa: E402
    exp1_mape_vs_cost_paradox,
    exp2_cost_ratio_crossover,
    exp3_tier_and_archetype_breakdown,
)


def main() -> int:
    e1 = exp1_mape_vs_cost_paradox.run_experiment()
    e2 = exp2_cost_ratio_crossover.run_experiment()
    e3 = exp3_tier_and_archetype_breakdown.run_experiment()
    print(
        f"Exp1: WAPE +{e1['deltas']['wape_delta_pp']} pp worse | "
        f"Net Savings=${e1['deltas']['net_cost_savings_usd']:,.2f} "
        f"({e1['deltas']['cost_reduction_pct']}%)"
    )
    print(
        f"Exp2: Dead zone at c_u/c_o={e2['dead_zone_ratio']} "
        f"(savings={e2['dead_zone_savings_pct']}%, losing={e2['dead_zone_losing_skus']}/120 SKUs)"
    )
    print(f"Exp3: Total losing SKUs={e3['losing_skus_total']}/{e3['total_skus']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
