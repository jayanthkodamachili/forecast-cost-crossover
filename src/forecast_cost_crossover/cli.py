"""Command-line diagnostic interface for forecast-cost-crossover.

Exists to run the symmetric vs. newsvendor quantile audit offline in one
command, printing a scannable comparison table and returning explicit exit
codes distinguishing a negative crossover verdict (2) from a runtime error (1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forecast_cost_crossover.catalog import generate_catalog
from forecast_cost_crossover.config import CrossoverValidationError, load_policy
from forecast_cost_crossover.evaluator import ModelCostSummary, evaluate_predictions
from forecast_cost_crossover.models import fit_and_forecast_both
from forecast_cost_crossover.sql_matrix import build_cost_matrix_via_sql

EXIT_QUANTILE_WINS = 0
EXIT_RUNTIME_ERROR = 1
EXIT_SYMMETRIC_WINS = 2


def run_crossover_audit(
    policy_path: str | Path,
    cost_ratio: float | None = None,
) -> tuple[ModelCostSummary, ModelCostSummary, dict[str, object]]:
    """Run full SQL cost matrix, dual forecasting, and asymmetric cost comparison."""
    cfg = load_policy(policy_path)
    cat = generate_catalog(cfg, cost_ratio_override=cost_ratio)
    matrix = build_cost_matrix_via_sql(cat, cfg)
    test_df = fit_and_forecast_both(cat.demand, matrix, cfg)

    sym = evaluate_predictions(test_df, "symmetric_pred", "symmetric_rmse_mean")
    qnt = evaluate_predictions(test_df, "quantile_pred", "newsvendor_quantile")

    merged = sym.per_sku.merge(
        qnt.per_sku[["sku_id", "total_cost_usd"]],
        on="sku_id",
        suffixes=("_sym", "_qnt"),
    )
    skus_lost = int((merged["total_cost_usd_qnt"] > merged["total_cost_usd_sym"]).sum())
    savings = round(sym.total_cost_usd - qnt.total_cost_usd, 2)

    diag = {
        "rows_total": int(len(cat.demand)),
        "test_rows": int(len(test_df)),
        "total_skus": int(len(merged)),
        "skus_where_quantile_lost": skus_lost,
        "cost_ratio_override": cost_ratio,
        "net_cost_savings_usd": savings,
    }
    return sym, qnt, diag


def format_table(
    sym: ModelCostSummary,
    qnt: ModelCostSummary,
    diag: dict[str, object],
) -> str:
    savings = sym.total_cost_usd - qnt.total_cost_usd
    verdict = "QUANTILE_WINS" if savings > 0 else "SYMMETRIC_WINS"
    ratio_lbl = (
        f"Uniform c_u/c_o = {diag['cost_ratio_override']}"
        if diag["cost_ratio_override"] is not None
        else "Mixed Archetype Economics"
    )
    lines = [
        "=== Forecast Cost Crossover Audit ===",
        f"Rows: {diag['rows_total']:,} | Regime: {ratio_lbl} | SKUs: {diag['total_skus']}",
        "",
        f"{'Metric':<26} {'Symmetric Mean':>16} {'Newsvendor Q*':>16} {'Delta':>14}",
        "-" * 76,
        (
            f"{'RMSE (symmetric)':<26} {sym.rmse:>16.4f} "
            f"{qnt.rmse:>16.4f} {qnt.rmse - sym.rmse:>+14.4f}"
        ),
        (
            f"{'WAPE % (symmetric)':<26} {sym.wape_pct:>16.2f} {qnt.wape_pct:>16.2f} "
            f"{qnt.wape_pct - sym.wape_pct:>+14.2f}"
        ),
        (
            f"{'Underage Cost ($)':<26} {sym.underage_cost_usd:>16,.2f} "
            f"{qnt.underage_cost_usd:>16,.2f} "
            f"{qnt.underage_cost_usd - sym.underage_cost_usd:>+14,.2f}"
        ),
        (
            f"{'Overage Cost ($)':<26} {sym.overage_cost_usd:>16,.2f} "
            f"{qnt.overage_cost_usd:>16,.2f} "
            f"{qnt.overage_cost_usd - sym.overage_cost_usd:>+14,.2f}"
        ),
        (
            f"{'Total Inventory Cost ($)':<26} {sym.total_cost_usd:>16,.2f} "
            f"{qnt.total_cost_usd:>16,.2f} {qnt.total_cost_usd - sym.total_cost_usd:>+14,.2f}"
        ),
        "-" * 76,
        (
            f"Verdict: {verdict} (Net Savings: ${savings:,.2f} | "
            f"Losing SKUs: {diag['skus_where_quantile_lost']}/{diag['total_skus']})"
        ),
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crossover-audit",
        description="Compare symmetric RMSE point forecasts against newsvendor quantile forecasts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    cmp_p = sub.add_parser("compare", help="Run symmetric vs. quantile cost comparison")
    cmp_p.add_argument("--policy", default="config/default_policy.yaml", help="YAML policy path")
    cmp_p.add_argument(
        "--cost-ratio",
        type=float,
        default=None,
        help="Optional uniform c_u / c_o ratio override (> 0)",
    )
    cmp_p.add_argument("--json", action="store_true", help="Emit JSON summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            sym, qnt, diag = run_crossover_audit(args.policy, cost_ratio=args.cost_ratio)
            if args.json:
                print(
                    json.dumps(
                        {
                            "diagnostics": diag,
                            "symmetric": {
                                "rmse": sym.rmse,
                                "wape_pct": sym.wape_pct,
                                "underage_cost_usd": sym.underage_cost_usd,
                                "overage_cost_usd": sym.overage_cost_usd,
                                "total_cost_usd": sym.total_cost_usd,
                            },
                            "quantile": {
                                "rmse": qnt.rmse,
                                "wape_pct": qnt.wape_pct,
                                "underage_cost_usd": qnt.underage_cost_usd,
                                "overage_cost_usd": qnt.overage_cost_usd,
                                "total_cost_usd": qnt.total_cost_usd,
                            },
                        },
                        indent=2,
                    )
                )
            else:
                print(format_table(sym, qnt, diag))
            return EXIT_QUANTILE_WINS if diag["net_cost_savings_usd"] > 0 else EXIT_SYMMETRIC_WINS
    except CrossoverValidationError as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    except Exception as exc:  # pragma: no cover
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    return EXIT_RUNTIME_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
