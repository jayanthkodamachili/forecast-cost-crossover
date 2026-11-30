"""YAML policy loader and boundary validator for forecast-cost-crossover.

Exists so every economic ratio, quantile clipping bound, regularization penalty,
and ABC-XYZ threshold is read from config/default_policy.yaml and validated at
load time rather than scattered across modeling modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class CrossoverValidationError(ValueError):
    """Raised when policy configuration or modeling inputs violate invariants."""


@dataclass(frozen=True)
class CatalogConfig:
    num_skus: int
    num_days: int
    train_days: int
    test_days: int
    start_date: str


@dataclass(frozen=True)
class ModelConfig:
    ridge_alpha: float
    min_residual_window: int
    min_quantile: float
    max_quantile: float


@dataclass(frozen=True)
class EconomicsConfig:
    cost_ratio_override: float | None
    override_overage_cost_usd: float


@dataclass(frozen=True)
class AbcXyzConfig:
    abc_a_cutoff: float
    abc_b_cutoff: float
    xyz_x_cv_max: float
    xyz_y_cv_max: float


@dataclass(frozen=True)
class CrossoverConfig:
    seed: int
    catalog: CatalogConfig
    model: ModelConfig
    economics: EconomicsConfig
    abc_xyz: AbcXyzConfig


def _pos(name: str, value: float) -> None:
    if value <= 0.0:
        raise CrossoverValidationError(f"{name} must be strictly positive, got {value}")


def parse_policy_dict(raw: dict[str, Any]) -> CrossoverConfig:
    """Validate raw policy mapping and construct an immutable CrossoverConfig."""
    if not isinstance(raw, dict):
        raise CrossoverValidationError("Policy root must be a YAML mapping")
    for sec in ("seed", "catalog", "model", "economics", "abc_xyz"):
        if sec not in raw:
            raise CrossoverValidationError(f"Missing required policy section: '{sec}'")

    cat = raw["catalog"]
    n_skus = int(cat["num_skus"])
    n_days = int(cat["num_days"])
    tr_days = int(cat["train_days"])
    te_days = int(cat["test_days"])
    _pos("catalog.num_skus", n_skus)
    _pos("catalog.num_days", n_days)
    _pos("catalog.train_days", tr_days)
    _pos("catalog.test_days", te_days)
    if tr_days + te_days != n_days:
        raise CrossoverValidationError(
            f"catalog.train_days ({tr_days}) + catalog.test_days ({te_days}) != {n_days}"
        )

    mod = raw["model"]
    alpha = float(mod["ridge_alpha"])
    min_win = int(mod["min_residual_window"])
    min_q = float(mod["min_quantile"])
    max_q = float(mod["max_quantile"])
    if alpha < 0.0:
        raise CrossoverValidationError(f"model.ridge_alpha must be >= 0, got {alpha}")
    _pos("model.min_residual_window", min_win)
    if not (0.0 < min_q < max_q < 1.0):
        raise CrossoverValidationError("model quantiles must satisfy 0 < min_q < max_q < 1")

    econ = raw["economics"]
    raw_override = econ.get("cost_ratio_override")
    ratio_override = None if raw_override is None else float(raw_override)
    if ratio_override is not None and ratio_override <= 0.0:
        raise CrossoverValidationError(
            f"economics.cost_ratio_override must be > 0 when set, got {ratio_override}"
        )
    ov_cost = float(econ["override_overage_cost_usd"])
    _pos("economics.override_overage_cost_usd", ov_cost)

    abc = raw["abc_xyz"]
    a_cut = float(abc["abc_a_cutoff"])
    b_cut = float(abc["abc_b_cutoff"])
    x_max = float(abc["xyz_x_cv_max"])
    y_max = float(abc["xyz_y_cv_max"])
    if not (0.0 < a_cut < b_cut < 1.0):
        raise CrossoverValidationError("abc_xyz cutoffs must satisfy 0 < a < b < 1")
    if not (0.0 < x_max < y_max):
        raise CrossoverValidationError("abc_xyz CV thresholds must satisfy 0 < x < y")

    return CrossoverConfig(
        seed=int(raw["seed"]),
        catalog=CatalogConfig(
            num_skus=n_skus,
            num_days=n_days,
            train_days=tr_days,
            test_days=te_days,
            start_date=str(cat["start_date"]),
        ),
        model=ModelConfig(
            ridge_alpha=alpha,
            min_residual_window=min_win,
            min_quantile=min_q,
            max_quantile=max_q,
        ),
        economics=EconomicsConfig(
            cost_ratio_override=ratio_override,
            override_overage_cost_usd=ov_cost,
        ),
        abc_xyz=AbcXyzConfig(
            abc_a_cutoff=a_cut,
            abc_b_cutoff=b_cut,
            xyz_x_cv_max=x_max,
            xyz_y_cv_max=y_max,
        ),
    )


def load_policy(path: str | Path) -> CrossoverConfig:
    """Load and validate CrossoverConfig from a YAML file."""
    p = Path(path)
    if not p.exists():
        raise CrossoverValidationError(f"Policy file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return parse_policy_dict(raw)
