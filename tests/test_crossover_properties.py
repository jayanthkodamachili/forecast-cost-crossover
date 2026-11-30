"""Property tests for newsvendor crossover regimes and economic invariants."""

from __future__ import annotations

import unittest

import numpy as np

from forecast_cost_crossover.catalog import generate_catalog
from forecast_cost_crossover.cli import run_crossover_audit
from forecast_cost_crossover.config import parse_policy_dict
from forecast_cost_crossover.models import build_sku_features, fit_and_forecast_both
from forecast_cost_crossover.sql_matrix import build_cost_matrix_via_sql
from tests.test_config import _valid_raw


class TestCrossoverProperties(unittest.TestCase):
    def setUp(self) -> None:
        raw = _valid_raw()
        raw["catalog"]["num_skus"] = 20
        raw["catalog"]["num_days"] = 180
        raw["catalog"]["train_days"] = 120
        raw["catalog"]["test_days"] = 60
        self.cfg = parse_policy_dict(raw)

    def test_feature_matrix_has_eight_columns_with_unit_intercept(self) -> None:
        cat = generate_catalog(self.cfg)
        grp = cat.demand.loc[cat.demand["sku_id"] == "SKU-0001"]
        x = build_sku_features(grp)
        self.assertEqual(x.shape, (self.cfg.catalog.num_days, 8))
        self.assertTrue(np.all(x[:, 0] == 1.0))

    def test_feature_matrix_is_finite_for_every_sku(self) -> None:
        cat = generate_catalog(self.cfg)
        for _, grp in cat.demand.groupby("sku_id"):
            x = build_sku_features(grp)
            self.assertTrue(np.all(np.isfinite(x)))

    def test_critical_fractile_increases_monotonically_with_cost_ratio(self) -> None:
        qs = []
        for ratio in (0.5, 1.0, 2.0, 6.0):
            cat = generate_catalog(self.cfg, cost_ratio_override=ratio)
            mat = build_cost_matrix_via_sql(cat, self.cfg)
            qs.append(float(mat["critical_fractile"].mean()))
        self.assertTrue(all(a < b for a, b in zip(qs, qs[1:])))

    def test_quantile_predictions_shift_upward_monotonically_with_cost_ratio(self) -> None:
        means = []
        for ratio in (0.4, 1.0, 3.0, 8.0):
            cat = generate_catalog(self.cfg, cost_ratio_override=ratio)
            mat = build_cost_matrix_via_sql(cat, self.cfg)
            te = fit_and_forecast_both(cat.demand, mat, self.cfg)
            means.append(float(te["quantile_pred"].mean()))
        self.assertTrue(all(a < b for a, b in zip(means, means[1:])))

    def test_symmetric_predictions_are_invariant_to_cost_ratio_override(self) -> None:
        c1 = generate_catalog(self.cfg, cost_ratio_override=0.5)
        c2 = generate_catalog(self.cfg, cost_ratio_override=6.0)
        m1 = build_cost_matrix_via_sql(c1, self.cfg)
        m2 = build_cost_matrix_via_sql(c2, self.cfg)
        t1 = fit_and_forecast_both(c1.demand, m1, self.cfg)
        t2 = fit_and_forecast_both(c2.demand, m2, self.cfg)
        np.testing.assert_allclose(t1["symmetric_pred"], t2["symmetric_pred"])

    def test_extreme_high_ratio_saves_more_dollars_than_near_symmetric_ratio(self) -> None:
        p = "config/default_policy.yaml"
        _, _, d_mid = run_crossover_audit(p, cost_ratio=1.3)
        _, _, d_high = run_crossover_audit(p, cost_ratio=4.0)
        self.assertGreater(
            float(d_high["net_cost_savings_usd"]), float(d_mid["net_cost_savings_usd"])
        )

    def test_extreme_low_ratio_perishable_regime_also_beats_symmetric_mean(self) -> None:
        p = "config/default_policy.yaml"
        sym, qnt, d = run_crossover_audit(p, cost_ratio=0.4)
        self.assertGreater(float(d["net_cost_savings_usd"]), 0.0)
        self.assertLess(qnt.overage_cost_usd, sym.overage_cost_usd)

    def test_near_symmetric_ratio_has_more_losing_skus_than_extreme_ratio(self) -> None:
        p = "config/default_policy.yaml"
        _, _, d_mid = run_crossover_audit(p, cost_ratio=1.3)
        _, _, d_high = run_crossover_audit(p, cost_ratio=8.0)
        self.assertGreater(
            int(d_mid["skus_where_quantile_lost"]), int(d_high["skus_where_quantile_lost"])
        )

    def test_sql_cost_matrix_revenue_ordering_is_descending(self) -> None:
        cat = generate_catalog(self.cfg)
        mat = build_cost_matrix_via_sql(cat, self.cfg)
        revs = mat["train_revenue"].to_numpy()
        self.assertTrue(np.all(revs[:-1] >= revs[1:]))

    def test_sql_cost_matrix_demand_cv_is_non_negative(self) -> None:
        cat = generate_catalog(self.cfg)
        mat = build_cost_matrix_via_sql(cat, self.cfg)
        self.assertTrue((mat["demand_cv"] >= 0.0).all())

    def test_default_policy_is_deterministic_across_repeated_cli_audits(self) -> None:
        p = "config/default_policy.yaml"
        s1, q1, d1 = run_crossover_audit(p)
        s2, q2, d2 = run_crossover_audit(p)
        self.assertEqual(s1.total_cost_usd, s2.total_cost_usd)
        self.assertEqual(q1.total_cost_usd, q2.total_cost_usd)
        self.assertEqual(d1, d2)

    def test_steady_staple_archetype_has_near_symmetric_cost_ratio(self) -> None:
        cat = generate_catalog(self.cfg)
        st = cat.skus.loc[cat.skus["archetype"] == "steady_staple"]
        ratios = st["underage_cost_usd"] / st["overage_cost_usd"]
        self.assertTrue(((ratios >= 0.6) & (ratios <= 1.8)).all())

    def test_promo_days_have_higher_mean_demand_than_non_promo_days(self) -> None:
        cat = generate_catalog(self.cfg)
        p_mean = float(cat.demand.loc[cat.demand["is_promo"] == 1, "actual_demand"].mean())
        n_mean = float(cat.demand.loc[cat.demand["is_promo"] == 0, "actual_demand"].mean())
        self.assertGreater(p_mean, n_mean * 1.25)

    def test_zero_alpha_config_is_accepted_as_unregularized_ols(self) -> None:
        raw = _valid_raw()
        raw["model"]["ridge_alpha"] = 0.0
        cfg = parse_policy_dict(raw)
        self.assertEqual(cfg.model.ridge_alpha, 0.0)

    def test_all_sku_ids_are_unique_in_catalog(self) -> None:
        cat = generate_catalog(self.cfg)
        self.assertEqual(cat.skus["sku_id"].nunique(), self.cfg.catalog.num_skus)


if __name__ == "__main__":
    unittest.main()
