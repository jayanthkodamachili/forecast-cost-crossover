"""Property tests for asymmetric cost evaluation and symmetric metric inversion."""

from __future__ import annotations

import unittest

import pandas as pd

from forecast_cost_crossover.catalog import generate_catalog
from forecast_cost_crossover.config import CrossoverValidationError, parse_policy_dict
from forecast_cost_crossover.evaluator import evaluate_predictions
from forecast_cost_crossover.models import fit_and_forecast_both
from forecast_cost_crossover.sql_matrix import build_cost_matrix_via_sql
from tests.test_config import _valid_raw


class TestEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw()
        raw["catalog"]["num_skus"] = 24
        raw["catalog"]["num_days"] = 180
        raw["catalog"]["train_days"] = 120
        raw["catalog"]["test_days"] = 60
        self.cfg = parse_policy_dict(raw)
        self.cat = generate_catalog(self.cfg)
        self.mat = build_cost_matrix_via_sql(self.cat, self.cfg)
        self.test_df = fit_and_forecast_both(self.cat.demand, self.mat, self.cfg)

    def test_total_cost_equals_underage_plus_overage_cost(self) -> None:
        res = evaluate_predictions(self.test_df, "symmetric_pred", "sym")
        self.assertAlmostEqual(
            res.total_cost_usd, res.underage_cost_usd + res.overage_cost_usd, places=2
        )

    def test_perfect_forecast_yields_zero_rmse_wape_and_zero_cost(self) -> None:
        df = self.test_df.copy()
        df["oracle"] = df["actual_demand"].astype(float)
        res = evaluate_predictions(df, "oracle", "oracle")
        self.assertEqual(res.rmse, 0.0)
        self.assertEqual(res.wape_pct, 0.0)
        self.assertEqual(res.total_cost_usd, 0.0)

    def test_missing_prediction_column_raises_validation_error(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            evaluate_predictions(self.test_df, "missing_col", "bad")

    def test_empty_test_frame_raises_validation_error(self) -> None:
        empty = self.test_df.iloc[:0].copy()
        with self.assertRaises(CrossoverValidationError):
            evaluate_predictions(empty, "symmetric_pred", "bad")

    def test_quantile_model_beats_symmetric_model_on_mixed_economic_cost(self) -> None:
        sym = evaluate_predictions(self.test_df, "symmetric_pred", "sym")
        qnt = evaluate_predictions(self.test_df, "quantile_pred", "qnt")
        self.assertLess(qnt.total_cost_usd, sym.total_cost_usd)

    def test_quantile_model_scores_worse_on_symmetric_rmse_while_saving_dollars(self) -> None:
        sym = evaluate_predictions(self.test_df, "symmetric_pred", "sym")
        qnt = evaluate_predictions(self.test_df, "quantile_pred", "qnt")
        self.assertGreater(qnt.rmse, sym.rmse)
        self.assertLess(qnt.total_cost_usd, sym.total_cost_usd)

    def test_per_sku_summary_sum_matches_catalog_total_cost(self) -> None:
        res = evaluate_predictions(self.test_df, "quantile_pred", "qnt")
        self.assertAlmostEqual(
            float(res.per_sku["total_cost_usd"].sum()), res.total_cost_usd, delta=1.0
        )

    def test_over_forecasting_incurs_only_overage_cost_and_zero_underage_cost(self) -> None:
        df = self.test_df.head(20).copy()
        df["always_high"] = df["actual_demand"] + 10.0
        res = evaluate_predictions(df, "always_high", "high")
        self.assertEqual(res.underage_cost_usd, 0.0)
        self.assertGreater(res.overage_cost_usd, 0.0)
        self.assertEqual(res.stockout_units, 0)

    def test_under_forecasting_incurs_only_underage_cost_and_zero_overage_cost(self) -> None:
        df = self.test_df.head(20).copy()
        df["always_zero"] = 0.0
        res = evaluate_predictions(df, "always_zero", "zero")
        self.assertEqual(res.overage_cost_usd, 0.0)
        self.assertGreater(res.underage_cost_usd, 0.0)
        self.assertEqual(res.overstock_units, 0)

    def test_zero_total_actual_demand_yields_zero_wape_without_division_error(self) -> None:
        df = pd.DataFrame(
            {
                "sku_id": ["S1", "S1"],
                "archetype": ["steady", "steady"],
                "abc_tier": ["A", "A"],
                "xyz_tier": ["X", "X"],
                "actual_demand": [0, 0],
                "pred": [1.0, 0.0],
                "underage_cost_usd": [2.0, 2.0],
                "overage_cost_usd": [1.0, 1.0],
            }
        )
        res = evaluate_predictions(df, "pred", "zero_demand")
        self.assertEqual(res.wape_pct, 0.0)
        self.assertEqual(res.overage_cost_usd, 1.0)


if __name__ == "__main__":
    unittest.main()
