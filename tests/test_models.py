"""Property tests for symmetric ridge mean vs. newsvendor quantile models."""

from __future__ import annotations

import unittest

import numpy as np

from forecast_cost_crossover.catalog import generate_catalog
from forecast_cost_crossover.config import CrossoverValidationError, parse_policy_dict
from forecast_cost_crossover.models import fit_and_forecast_both, fit_ridge
from forecast_cost_crossover.sql_matrix import build_cost_matrix_via_sql
from tests.test_config import _valid_raw


class TestModels(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = parse_policy_dict(_valid_raw())
        self.cat = generate_catalog(self.cfg)
        self.mat = build_cost_matrix_via_sql(self.cat, self.cfg)

    def test_fit_ridge_recovers_exact_linear_signal_with_zero_alpha(self) -> None:
        rng = np.random.default_rng(1)
        x = np.column_stack([np.ones(80), rng.normal(size=(80, 2))])
        beta_true = np.array([5.0, 2.5, -1.5])
        y = x @ beta_true
        beta_hat = fit_ridge(x, y, alpha=0.0)
        np.testing.assert_allclose(beta_hat, beta_true, atol=1e-8)

    def test_fit_ridge_does_not_shrink_intercept_under_large_alpha(self) -> None:
        """Pins intercept-penalty invariance: large ridge alpha must not bias constant y."""
        x = np.column_stack([np.ones(50), np.linspace(-1.0, 1.0, 50)])
        y = np.full(50, 12.0)
        beta = fit_ridge(x, y, alpha=1000.0)
        self.assertAlmostEqual(float(beta[0]), 12.0, places=5)

    def test_fit_ridge_rejects_empty_matrix(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            fit_ridge(np.empty((0, 3)), np.empty((0,)), alpha=1.0)

    def test_fit_ridge_rejects_mismatched_target_length(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            fit_ridge(np.ones((5, 2)), np.ones(4), alpha=1.0)

    def test_fit_ridge_rejects_nan_or_inf_inputs(self) -> None:
        x = np.ones((5, 2))
        x[0, 1] = np.nan
        with self.assertRaises(CrossoverValidationError):
            fit_ridge(x, np.ones(5), alpha=1.0)

    def test_forecasts_are_always_non_negative_and_finite(self) -> None:
        res = fit_and_forecast_both(self.cat.demand, self.mat, self.cfg)
        self.assertTrue(np.all(np.isfinite(res["symmetric_pred"])))
        self.assertTrue(np.all(np.isfinite(res["quantile_pred"])))
        self.assertTrue((res["symmetric_pred"] >= 0.0).all())
        self.assertTrue((res["quantile_pred"] >= 0.0).all())

    def test_high_margin_skus_receive_higher_quantile_forecasts_than_mean(self) -> None:
        res = fit_and_forecast_both(self.cat.demand, self.mat, self.cfg)
        hm = res.loc[res["archetype"] == "high_margin_volatile"]
        self.assertGreater(float(hm["quantile_pred"].mean()), float(hm["symmetric_pred"].mean()))

    def test_perishable_skus_receive_lower_quantile_forecasts_than_mean(self) -> None:
        res = fit_and_forecast_both(self.cat.demand, self.mat, self.cfg)
        perish = res.loc[res["archetype"] == "perishable_high_holding"]
        self.assertLess(
            float(perish["quantile_pred"].mean()), float(perish["symmetric_pred"].mean())
        )

    def test_critical_fractile_is_clipped_within_configured_bounds(self) -> None:
        cat_ext = generate_catalog(self.cfg, cost_ratio_override=500.0)
        mat_ext = build_cost_matrix_via_sql(cat_ext, self.cfg)
        res = fit_and_forecast_both(cat_ext.demand, mat_ext, self.cfg)
        self.assertTrue((res["critical_fractile"] <= self.cfg.model.max_quantile).all())
        self.assertTrue((res["critical_fractile"] >= self.cfg.model.min_quantile).all())

    def test_missing_sku_in_cost_matrix_raises_validation_error(self) -> None:
        trimmed = self.mat.iloc[1:].copy()
        with self.assertRaises(CrossoverValidationError):
            fit_and_forecast_both(self.cat.demand, trimmed, self.cfg)

    def test_insufficient_training_window_raises_validation_error(self) -> None:
        raw = _valid_raw()
        raw["model"]["min_residual_window"] = 80
        strict_cfg = parse_policy_dict(raw)
        with self.assertRaises(CrossoverValidationError):
            fit_and_forecast_both(self.cat.demand, self.mat, strict_cfg)

    def test_test_frame_row_count_equals_num_skus_times_test_days(self) -> None:
        res = fit_and_forecast_both(self.cat.demand, self.mat, self.cfg)
        self.assertEqual(len(res), self.cfg.catalog.num_skus * self.cfg.catalog.test_days)


if __name__ == "__main__":
    unittest.main()
