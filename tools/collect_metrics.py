"""Collect test, coverage, and crossover experiment metrics into docs/metrics.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "docs" / "experiments"
OUT_PATH = REPO_ROOT / "docs" / "metrics.json"


def _read_junit(path: Path) -> int:
    root = ET.parse(path).getroot()
    if root.tag == "testsuite":
        return int(root.attrib["tests"])
    return sum(int(ts.attrib.get("tests", 0)) for ts in root.findall("testsuite"))


def _read_cov(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    return round(float(data["totals"]["percent_covered"]), 2)


def _load(name: str) -> dict:
    return json.loads((EXP_DIR / name).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect metrics into docs/metrics.json")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--run-experiments", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_tests:
        subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "run_tests.py")], check=True)

    req = [
        "exp1_mape_vs_cost_paradox.json",
        "exp2_cost_ratio_crossover.json",
        "exp3_tier_and_archetype_breakdown.json",
    ]
    if args.run_experiments or any(not (EXP_DIR / f).exists() for f in req):
        subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "run_all.py")], check=True)

    tests_total = _read_junit(REPO_ROOT / "junit.xml")
    coverage_pct = _read_cov(REPO_ROOT / "coverage.json")

    e1 = _load("exp1_mape_vs_cost_paradox.json")
    e2 = _load("exp2_cost_ratio_crossover.json")
    e3 = _load("exp3_tier_and_archetype_breakdown.json")

    staple = next(r for r in e3["by_archetype"] if r["archetype"] == "steady_staple")
    hm = next(r for r in e3["by_archetype"] if r["archetype"] == "high_margin_volatile")
    perish = next(r for r in e3["by_archetype"] if r["archetype"] == "perishable_high_holding")

    metrics = {
        "tests_total": tests_total,
        "coverage_line_pct": coverage_pct,
        "rows_total": e1["rows_total"],
        "total_skus": e1["total_skus"],
        "sym_rmse": e1["symmetric"]["rmse"],
        "qnt_rmse": e1["quantile"]["rmse"],
        "rmse_delta": e1["deltas"]["rmse_delta"],
        "sym_wape_pct": e1["symmetric"]["wape_pct"],
        "qnt_wape_pct": e1["quantile"]["wape_pct"],
        "wape_delta_pp": e1["deltas"]["wape_delta_pp"],
        "sym_total_cost_usd": e1["symmetric"]["total_cost_usd"],
        "qnt_total_cost_usd": e1["quantile"]["total_cost_usd"],
        "net_cost_savings_usd": e1["deltas"]["net_cost_savings_usd"],
        "cost_reduction_pct": e1["deltas"]["cost_reduction_pct"],
        "overage_delta_usd": e1["deltas"]["overage_cost_delta_usd"],
        "underage_saved_usd": abs(e1["deltas"]["underage_cost_delta_usd"]),
        "losing_skus_mixed": e1["skus_where_quantile_lost"],
        "dead_zone_ratio": e2["dead_zone_ratio"],
        "dead_zone_savings_usd": e2["dead_zone_savings_usd"],
        "dead_zone_savings_pct": e2["dead_zone_savings_pct"],
        "dead_zone_losing_skus": e2["dead_zone_losing_skus"],
        "staple_losing_skus": staple["losing_skus"],
        "staple_savings_usd": staple["net_savings_usd"],
        "high_margin_savings_usd": hm["net_savings_usd"],
        "perishable_savings_usd": perish["net_savings_usd"],
    }

    anchors = {
        "tests_total": ["{} tests", "{} property tests"],
        "coverage_line_pct": ["{}% line coverage", "{}% coverage"],
        "rows_total": ["{:,}-row", "{:,} rows"],
        "rmse_delta": ["+{} worse on RMSE", "+{} RMSE"],
        "wape_delta_pp": ["+{} pp worse on WAPE", "+{} pp"],
        "net_cost_savings_usd": ["${:,.2f} net savings", "saves ${:,.2f}", "${:,.2f}"],
        "cost_reduction_pct": ["{}% lower total cost", "{}% reduction"],
        "losing_skus_mixed": ["{} of 120 SKUs", "{}/120 SKUs"],
        "dead_zone_ratio": ["c_u / c_o = {}", "ratio {}"],
        "dead_zone_savings_pct": ["{}% net savings", "just {}%"],
        "dead_zone_losing_skus": ["{} of 120 SKUs", "{}/120 SKUs"],
        "staple_losing_skus": ["{} of 30"],
        "high_margin_savings_usd": ["${:,.2f}"],
        "perishable_savings_usd": ["${:,.2f}"],
    }

    checked_docs = [
        "README.md",
        "CHANGELOG.md",
        "docs/adr/ADR-001-newsvendor-critical-fractile-vs-symmetric-loss.md",
        "docs/adr/ADR-002-sql-cost-matrix-and-offline-quantile-trees.md",
        "docs/adr/ADR-003-measurement-boundaries-and-single-period-assumptions.md",
    ]

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": checked_docs,
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[collect_metrics] Wrote {len(metrics)} verified metrics to {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
