"""Property tests for YAML policy parsing and boundary validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from forecast_cost_crossover.config import (
    CrossoverValidationError,
    load_policy,
    parse_policy_dict,
)

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "config" / "default_policy.yaml"


def _valid_raw() -> dict:
    return {
        "seed": 77,
        "catalog": {
            "num_skus": 16,
            "num_days": 90,
            "train_days": 60,
            "test_days": 30,
            "start_date": "2024-01-01",
        },
        "model": {
            "ridge_alpha": 1.5,
            "min_residual_window": 20,
            "min_quantile": 0.08,
            "max_quantile": 0.96,
        },
        "economics": {
            "cost_ratio_override": None,
            "override_overage_cost_usd": 1.5,
        },
        "abc_xyz": {
            "abc_a_cutoff": 0.70,
            "abc_b_cutoff": 0.90,
            "xyz_x_cv_max": 0.45,
            "xyz_y_cv_max": 0.90,
        },
    }


class TestConfigValidation(unittest.TestCase):
    def test_default_policy_loads_with_expected_dimensions(self) -> None:
        cfg = load_policy(DEFAULT_POLICY)
        self.assertEqual(cfg.catalog.num_skus, 120)
        self.assertEqual(cfg.catalog.num_days, 600)

    def test_missing_policy_file_raises_validation_error(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            load_policy("/nonexistent/policy.yaml")

    def test_non_mapping_root_raises_validation_error(self) -> None:
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict([1, 2, 3])  # type: ignore[arg-type]

    def test_missing_section_raises_validation_error(self) -> None:
        raw = _valid_raw()
        del raw["economics"]
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_mismatched_train_plus_test_days_is_rejected(self) -> None:
        raw = _valid_raw()
        raw["catalog"]["test_days"] = 25
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_zero_num_skus_is_rejected(self) -> None:
        raw = _valid_raw()
        raw["catalog"]["num_skus"] = 0
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_negative_ridge_alpha_is_rejected(self) -> None:
        raw = _valid_raw()
        raw["model"]["ridge_alpha"] = -0.1
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_inverted_quantile_bounds_are_rejected(self) -> None:
        raw = _valid_raw()
        raw["model"]["min_quantile"] = 0.8
        raw["model"]["max_quantile"] = 0.6
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_quantile_bounds_outside_unit_interval_are_rejected(self) -> None:
        raw = _valid_raw()
        raw["model"]["max_quantile"] = 1.0
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_non_positive_cost_ratio_override_is_rejected(self) -> None:
        raw = _valid_raw()
        raw["economics"]["cost_ratio_override"] = 0.0
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_non_positive_override_overage_cost_is_rejected(self) -> None:
        raw = _valid_raw()
        raw["economics"]["override_overage_cost_usd"] = -2.0
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_non_monotonic_abc_cutoffs_are_rejected(self) -> None:
        raw = _valid_raw()
        raw["abc_xyz"]["abc_a_cutoff"] = 0.95
        raw["abc_xyz"]["abc_b_cutoff"] = 0.90
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_non_monotonic_xyz_thresholds_are_rejected(self) -> None:
        raw = _valid_raw()
        raw["abc_xyz"]["xyz_x_cv_max"] = 1.1
        raw["abc_xyz"]["xyz_y_cv_max"] = 0.9
        with self.assertRaises(CrossoverValidationError):
            parse_policy_dict(raw)

    def test_positive_cost_ratio_override_parses_cleanly(self) -> None:
        raw = _valid_raw()
        raw["economics"]["cost_ratio_override"] = 2.5
        cfg = parse_policy_dict(raw)
        self.assertEqual(cfg.economics.cost_ratio_override, 2.5)

    def test_load_policy_from_temp_file_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.yaml"
            p.write_text(yaml.safe_dump(_valid_raw()), encoding="utf-8")
            cfg = load_policy(p)
            self.assertEqual(cfg.seed, 77)


if __name__ == "__main__":
    unittest.main()
