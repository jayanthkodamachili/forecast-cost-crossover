"""Symmetric error metrics (RMSE, WAPE/MAPE) vs. asymmetric newsvendor cost evaluator.

Exists to compute side-by-side accuracy metrics (which penalize over-forecasting
and under-forecasting identically) alongside total dollar underage + overage
cost across the full catalog, ABC tiers, and SKU archetypes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast_cost_crossover.config import CrossoverValidationError


@dataclass(frozen=True)
class ModelCostSummary:
    strategy: str
    rmse: float
    wape_pct: float
    mae: float
    bias: float
    underage_cost_usd: float
    overage_cost_usd: float
    total_cost_usd: float
    stockout_units: int
    overstock_units: int
    per_sku: pd.DataFrame


def evaluate_predictions(
    test_df: pd.DataFrame,
    pred_col: str,
    strategy_name: str,
) -> ModelCostSummary:
    """Compute symmetric forecast error metrics and asymmetric newsvendor cost."""
    if pred_col not in test_df.columns:
        raise CrossoverValidationError(f"Missing prediction column: '{pred_col}'")
    if test_df.empty:
        raise CrossoverValidationError("Cannot evaluate empty test DataFrame")

    actual = test_df["actual_demand"].to_numpy(dtype=np.float64)
    pred = test_df[pred_col].to_numpy(dtype=np.float64)
    cu = test_df["underage_cost_usd"].to_numpy(dtype=np.float64)
    co = test_df["overage_cost_usd"].to_numpy(dtype=np.float64)

    err = pred - actual
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    total_actual = float(np.sum(actual))
    wape_pct = 100.0 * float(np.sum(np.abs(err))) / total_actual if total_actual > 0 else 0.0

    # Newsvendor asymmetric economic loss
    shortage = np.maximum(0.0, actual - pred)
    excess = np.maximum(0.0, pred - actual)
    u_cost = shortage * cu
    o_cost = excess * co

    tmp = test_df[["sku_id", "archetype", "abc_tier", "xyz_tier"]].copy()
    tmp["underage_cost_usd"] = u_cost
    tmp["overage_cost_usd"] = o_cost
    tmp["total_cost_usd"] = u_cost + o_cost
    tmp["shortage_units"] = shortage
    tmp["excess_units"] = excess

    per_sku = (
        tmp.groupby(["sku_id", "archetype", "abc_tier", "xyz_tier"], as_index=False)
        .agg(
            underage_cost_usd=("underage_cost_usd", "sum"),
            overage_cost_usd=("overage_cost_usd", "sum"),
            total_cost_usd=("total_cost_usd", "sum"),
            shortage_units=("shortage_units", "sum"),
            excess_units=("excess_units", "sum"),
        )
    )
    for col in ("underage_cost_usd", "overage_cost_usd", "total_cost_usd"):
        per_sku[col] = per_sku[col].round(2)

    tot_u = round(float(np.sum(u_cost)), 2)
    tot_o = round(float(np.sum(o_cost)), 2)
    return ModelCostSummary(
        strategy=strategy_name,
        rmse=round(rmse, 4),
        wape_pct=round(wape_pct, 2),
        mae=round(mae, 4),
        bias=round(bias, 4),
        underage_cost_usd=tot_u,
        overage_cost_usd=tot_o,
        total_cost_usd=round(tot_u + tot_o, 2),
        stockout_units=int(round(float(np.sum(shortage)))),
        overstock_units=int(round(float(np.sum(excess)))),
        per_sku=per_sku,
    )
