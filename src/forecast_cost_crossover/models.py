"""Symmetric point forecaster vs. asymmetric newsvendor quantile forecaster.

Exists to contrast two forecasters sharing the exact same seasonal, lag, and
promotional feature set: an L2-regularized mean regressor (minimizing RMSE)
and a critical-fractile quantile forecaster targeting q* = c_u / (c_u + c_o)
via empirical training residual calibration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_cost_crossover.config import CrossoverConfig, CrossoverValidationError


def build_sku_features(grp: pd.DataFrame) -> np.ndarray:
    """Build strictly causal lag, rolling, seasonal, and promo features for one SKU."""
    y = grp["actual_demand"].to_numpy(dtype=np.float64)
    s = pd.Series(y)
    lag_7 = s.shift(7).bfill().to_numpy(dtype=np.float64)
    roll_14 = s.shift(1).rolling(14, min_periods=1).mean().bfill().to_numpy(dtype=np.float64)
    day_idx = grp["day_index"].to_numpy(dtype=np.float64)
    dow = grp["day_of_week"].to_numpy(dtype=np.float64)
    promo = grp["is_promo"].to_numpy(dtype=np.float64)

    return np.column_stack(
        [
            np.ones(len(grp), dtype=np.float64),
            lag_7,
            roll_14,
            promo,
            np.sin(2.0 * np.pi * day_idx / 365.0),
            np.cos(2.0 * np.pi * day_idx / 365.0),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
        ]
    )


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Solve closed-form L2-regularized linear regression without penalizing intercept."""
    if x.ndim != 2 or x.shape[0] == 0:
        raise CrossoverValidationError(f"Feature matrix X must be non-empty 2D, got {x.shape}")
    if y.ndim != 1 or len(y) != x.shape[0]:
        raise CrossoverValidationError("Target vector y must match X row count")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise CrossoverValidationError("Inputs contain NaN or Inf values")

    p = x.shape[1]
    reg = np.eye(p, dtype=np.float64) * alpha
    reg[0, 0] = 0.0  # Do not shrink intercept
    lhs = x.T @ x + reg
    rhs = x.T @ y
    return np.linalg.solve(lhs, rhs)


def fit_and_forecast_both(
    demand_df: pd.DataFrame,
    cost_matrix: pd.DataFrame,
    config: CrossoverConfig,
) -> pd.DataFrame:
    """Fit per-SKU symmetric mean and newsvendor quantile forecasts on train_days.

    Returns a test-horizon DataFrame containing actual_demand, symmetric_pred,
    quantile_pred, and the SKU's SQL-computed critical fractile and unit costs.
    """
    train_days = config.catalog.train_days
    alpha = config.model.ridge_alpha
    min_q = config.model.min_quantile
    max_q = config.model.max_quantile

    meta = cost_matrix.set_index("sku_id")
    frames: list[pd.DataFrame] = []

    for sku_id, grp in demand_df.sort_values(["sku_id", "day_index"]).groupby("sku_id", sort=True):
        if sku_id not in meta.index:
            raise CrossoverValidationError(f"SKU '{sku_id}' missing from SQL cost matrix")
        row = meta.loc[sku_id]
        x_all = build_sku_features(grp)
        y_all = grp["actual_demand"].to_numpy(dtype=np.float64)
        days = grp["day_index"].to_numpy(dtype=np.int64)

        tr = days < train_days
        te = ~tr
        if int(np.sum(tr)) < config.model.min_residual_window or not np.any(te):
            raise CrossoverValidationError(
                f"SKU '{sku_id}' has insufficient train ({int(np.sum(tr))}) or test rows"
            )

        beta = fit_ridge(x_all[tr], y_all[tr], alpha=alpha)
        tr_mean = np.clip(x_all[tr] @ beta, 0.0, None)
        te_mean = np.clip(x_all[te] @ beta, 0.0, None)

        # Calibrate additive residual quantile strictly on training residuals
        residuals = y_all[tr] - tr_mean
        raw_q = float(row["critical_fractile"])
        eff_q = float(np.clip(raw_q, min_q, max_q))
        q_offset = float(np.quantile(residuals, eff_q))
        te_quant = np.clip(te_mean + q_offset, 0.0, None)

        out = grp.loc[te, ["sku_id", "day_index", "sale_date", "actual_demand"]].copy()
        out["archetype"] = str(row["archetype"])
        out["abc_tier"] = str(row["abc_tier"])
        out["xyz_tier"] = str(row["xyz_tier"])
        out["underage_cost_usd"] = float(row["underage_cost_usd"])
        out["overage_cost_usd"] = float(row["overage_cost_usd"])
        out["critical_fractile"] = eff_q
        out["symmetric_pred"] = np.round(te_mean, 4)
        out["quantile_pred"] = np.round(te_quant, 4)
        frames.append(out)

    return pd.concat(frames, ignore_index=True)
