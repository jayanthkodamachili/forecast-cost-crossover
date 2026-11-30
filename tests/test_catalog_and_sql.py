"""Property tests for deterministic catalog generation and SQL cost matrix."""

from __future__ import annotations

import sqlite3
import unittest

import numpy as np
import pandas as pd

from forecast_cost_crossover.catalog import ARCHETYPE_SPECS, DemandCatalog, generate_catalog
from forecast_cost_crossover.config import CrossoverValidationError, parse_policy_dict
from forecast_cost_crossover.sql_matrix import _connect, _read_sql, build_cost_matrix_via_sql
from tests.test_config import _valid_raw


class TestCatalogAndSqlMatrix(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = parse_policy_dict(_valid_raw())

    def test_catalog_generation_is_bit_for_bit_deterministic(self) -> None:
        c1 = generate_catalog(self.cfg)
        c2 = generate_catalog(self.cfg)
        pd.testing.assert_frame_equal(c1.skus, c2.skus)
        pd.testing.assert_frame_equal(c1.demand, c2.demand)

    def test_all_four_economic_archetypes_are_populated(self) -> None:
        cat = generate_catalog(self.cfg)
        expected = {name for name, _ in ARCHETYPE_SPECS}
        self.assertEqual(set(cat.skus["archetype"].unique()), expected)

    def test_non_positive_cost_ratio_override_is_rejected(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            generate_catalog(self.cfg, cost_ratio_override=0.0)
        with self.assertRaises(CrossoverValidationError):
            generate_catalog(self.cfg, cost_ratio_override=-1.5)

    def test_uniform_cost_ratio_override_sets_exact_ratio_on_every_sku(self) -> None:
        cat = generate_catalog(self.cfg, cost_ratio_override=3.5)
        ratios = cat.skus["underage_cost_usd"] / cat.skus["overage_cost_usd"]
        self.assertTrue(np.allclose(ratios, 3.5, atol=1e-3))

    def test_perishable_archetype_has_overage_cost_greater_than_underage_cost(self) -> None:
        cat = generate_catalog(self.cfg)
        perish = cat.skus.loc[cat.skus["archetype"] == "perishable_high_holding"]
        self.assertTrue((perish["overage_cost_usd"] > perish["underage_cost_usd"]).all())

    def test_high_margin_archetype_has_underage_cost_greater_than_overage_cost(self) -> None:
        cat = generate_catalog(self.cfg)
        hm = cat.skus.loc[cat.skus["archetype"] == "high_margin_volatile"]
        self.assertTrue((hm["underage_cost_usd"] > hm["overage_cost_usd"]).all())

    def test_sql_cost_matrix_computes_exact_newsvendor_critical_fractile(self) -> None:
        cat = generate_catalog(self.cfg)
        mat = build_cost_matrix_via_sql(cat, self.cfg)
        expected_q = mat["underage_cost_usd"] / (
            mat["underage_cost_usd"] + mat["overage_cost_usd"]
        )
        self.assertTrue(np.allclose(mat["critical_fractile"], expected_q, atol=1e-3))

    def test_sql_cost_matrix_covers_every_sku_with_valid_abc_xyz_tiers(self) -> None:
        cat = generate_catalog(self.cfg)
        mat = build_cost_matrix_via_sql(cat, self.cfg)
        self.assertEqual(len(mat), self.cfg.catalog.num_skus)
        self.assertTrue(set(mat["abc_tier"]).issubset({"A", "B", "C"}))
        self.assertTrue(set(mat["xyz_tier"]).issubset({"X", "Y", "Z"}))

    def test_sql_abc_xyz_uses_training_horizon_only_to_prevent_test_leakage(self) -> None:
        cat = generate_catalog(self.cfg)
        m1 = build_cost_matrix_via_sql(cat, self.cfg)
        mut = cat.demand.copy()
        mut.loc[mut["day_index"] >= self.cfg.catalog.train_days, "actual_demand"] = 9999
        m2 = build_cost_matrix_via_sql(DemandCatalog(cat.skus, mut), self.cfg)
        pd.testing.assert_frame_equal(m1, m2)

    def test_empty_catalog_raises_validation_error_in_sql_layer(self) -> None:
        empty = DemandCatalog(skus=pd.DataFrame(), demand=pd.DataFrame())
        with self.assertRaises(CrossoverValidationError):
            build_cost_matrix_via_sql(empty, self.cfg)

    def test_missing_sql_file_raises_validation_error(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            _read_sql("missing.sql")

    def test_sql_schema_enforces_positive_cost_check_constraints(self) -> None:
        conn = _connect(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO sku_catalog VALUES ('S1', 'steady', 10.0, 0.0, 2.0, 5.0)"
                )
        finally:
            conn.close()

    def test_sql_schema_enforces_foreign_key_on_daily_demand(self) -> None:
        conn = _connect(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO daily_demand VALUES ('NOPE', 0, '2024-01-01', 0, 0, 5)"
                )
        finally:
            conn.close()

    def test_sql_schema_rejects_negative_actual_demand(self) -> None:
        conn = _connect(":memory:")
        try:
            conn.executescript(_read_sql("schema.sql"))
            conn.execute("INSERT INTO sku_catalog VALUES ('S1', 'steady', 10.0, 2.0, 2.0, 5.0)")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO daily_demand VALUES ('S1', 0, '2024-01-01', 0, 0, -2)")
        finally:
            conn.close()

    def test_long_tail_lumpy_archetype_contains_true_zero_demand_days(self) -> None:
        cat = generate_catalog(self.cfg)
        lumpy_ids = set(cat.skus.loc[cat.skus["archetype"] == "long_tail_lumpy", "sku_id"])
        sub = cat.demand.loc[cat.demand["sku_id"].isin(lumpy_ids)]
        self.assertGreater(float((sub["actual_demand"] == 0).mean()), 0.30)


if __name__ == "__main__":
    unittest.main()
