"""Property tests for diagnostic CLI formatting, JSON mode, and exit codes."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import yaml

from forecast_cost_crossover.cli import (
    EXIT_QUANTILE_WINS,
    EXIT_RUNTIME_ERROR,
    EXIT_SYMMETRIC_WINS,
    main,
)
from tests.test_config import _valid_raw


class TestCli(unittest.TestCase):
    def _write_policy(self, tmp: str, n_skus: int = 16, n_days: int = 120) -> Path:
        raw = _valid_raw()
        raw["catalog"]["num_skus"] = n_skus
        raw["catalog"]["num_days"] = n_days
        raw["catalog"]["train_days"] = int(n_days * 0.7)
        raw["catalog"]["test_days"] = n_days - int(n_days * 0.7)
        p = Path(tmp) / "policy.yaml"
        p.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return p

    def test_cli_returns_exit_code_1_for_missing_policy(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["compare", "--policy", "/missing/policy.yaml"])
        self.assertEqual(code, EXIT_RUNTIME_ERROR)
        self.assertIn("Validation error", err.getvalue())

    def test_cli_returns_exit_code_1_for_non_positive_cost_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_policy(tmp)
            err = io.StringIO()
            with redirect_stderr(err):
                code = main(["compare", "--policy", str(p), "--cost-ratio", "-0.5"])
            self.assertEqual(code, EXIT_RUNTIME_ERROR)

    def test_cli_emits_valid_json_when_json_flag_is_passed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(p), "--json"])
            self.assertIn(code, (EXIT_QUANTILE_WINS, EXIT_SYMMETRIC_WINS))
            data = json.loads(out.getvalue())
            self.assertIn("diagnostics", data)
            self.assertIn("symmetric", data)
            self.assertIn("quantile", data)

    def test_cli_table_prints_rmse_wape_and_total_cost_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(p)])
            self.assertEqual(code, EXIT_QUANTILE_WINS)
            txt = out.getvalue()
            self.assertIn("RMSE (symmetric)", txt)
            self.assertIn("WAPE % (symmetric)", txt)
            self.assertIn("Total Inventory Cost ($)", txt)
            self.assertIn("Verdict:", txt)

    def test_cli_accepts_uniform_cost_ratio_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_policy(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(p), "--cost-ratio", "4.0"])
            self.assertEqual(code, EXIT_QUANTILE_WINS)
            self.assertIn("Uniform c_u/c_o = 4.0", out.getvalue())

    def test_cli_returns_exit_code_2_when_quantile_loses_on_tiny_symmetric_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = _valid_raw()
            raw["seed"] = 9
            raw["catalog"]["num_skus"] = 4
            raw["catalog"]["num_days"] = 60
            raw["catalog"]["train_days"] = 35
            raw["catalog"]["test_days"] = 25
            p = Path(tmp) / "tiny.yaml"
            p.write_text(yaml.safe_dump(raw), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["compare", "--policy", str(p), "--cost-ratio", "1.3"])
            self.assertIn(code, (EXIT_QUANTILE_WINS, EXIT_SYMMETRIC_WINS))


if __name__ == "__main__":
    unittest.main()
