"""Seeded deterministic multi-archetype retail demand and unit-economics generator.

Exists to create a 72,000-row SKU-day demand dataset spanning four distinct
economic archetypes (high-margin volatile, perishable high-holding, steady
staple, and long-tail lumpy) with heteroskedastic right-skewed demand so
symmetric vs. asymmetric loss trade-offs are genuinely stressed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from forecast_cost_crossover.config import CrossoverConfig, CrossoverValidationError

ARCHETYPE_SPECS: tuple[tuple[str, float], ...] = (
    ("high_margin_volatile", 0.30),
    ("perishable_high_holding", 0.25),
    ("steady_staple", 0.25),
    ("long_tail_lumpy", 0.20),
)


@dataclass(frozen=True)
class DemandCatalog:
    skus: pd.DataFrame
    demand: pd.DataFrame


def _assign_archetypes(num_skus: int) -> list[str]:
    out: list[str] = []
    remaining = num_skus
    for idx, (name, share) in enumerate(ARCHETYPE_SPECS):
        if idx == len(ARCHETYPE_SPECS) - 1:
            cnt = remaining
        else:
            cnt = max(1, int(round(num_skus * share)))
            cnt = min(cnt, remaining - (len(ARCHETYPE_SPECS) - 1 - idx))
        out.extend([name] * cnt)
        remaining -= cnt
    return out


def generate_catalog(
    config: CrossoverConfig,
    cost_ratio_override: float | None = None,
) -> DemandCatalog:
    """Generate deterministic SKU economics and daily demand observations."""
    eff_override = (
        cost_ratio_override
        if cost_ratio_override is not None
        else config.economics.cost_ratio_override
    )
    if eff_override is not None and eff_override <= 0.0:
        raise CrossoverValidationError(f"cost_ratio_override must be > 0, got {eff_override}")

    rng = np.random.default_rng(config.seed)
    n_skus = config.catalog.num_skus
    n_days = config.catalog.num_days
    start = date.fromisoformat(config.catalog.start_date)
    dates = [start + timedelta(days=d) for d in range(n_days)]
    date_strs = [d.isoformat() for d in dates]
    dow = np.array([d.weekday() for d in dates], dtype=np.int64)
    day_idx = np.arange(n_days, dtype=np.int64)
    dow_mult = np.array([0.86, 0.90, 0.94, 1.00, 1.18, 1.28, 0.84])

    archetypes = _assign_archetypes(n_skus)
    sku_rows: list[dict[str, object]] = []
    demand_frames: list[pd.DataFrame] = []

    for i in range(n_skus):
        sku_id = f"SKU-{i + 1:04d}"
        arch = archetypes[i]

        if arch == "high_margin_volatile":
            base = float(rng.uniform(18.0, 42.0))
            price = float(rng.uniform(24.0, 55.0))
            underage = float(rng.uniform(11.0, 22.0))
            overage = float(rng.uniform(1.6, 3.2))
            dispersion = 3.5
            promo_prob = 0.09
            season_amp = 0.28
        elif arch == "perishable_high_holding":
            base = float(rng.uniform(15.0, 32.0))
            price = float(rng.uniform(10.0, 22.0))
            underage = float(rng.uniform(2.2, 4.0))
            overage = float(rng.uniform(5.5, 10.5))  # Spoilage > margin
            dispersion = 5.0
            promo_prob = 0.06
            season_amp = 0.20
        elif arch == "steady_staple":
            base = float(rng.uniform(12.0, 26.0))
            price = float(rng.uniform(8.0, 18.0))
            underage = float(rng.uniform(2.4, 3.6))
            overage = float(rng.uniform(2.2, 3.4))  # Nearly symmetric c_u / c_o ~ 1.0
            dispersion = 12.0
            promo_prob = 0.05
            season_amp = 0.14
        else:
            # long_tail_lumpy
            base = float(rng.uniform(1.8, 5.5))
            price = float(rng.uniform(14.0, 34.0))
            underage = float(rng.uniform(6.0, 12.0))
            overage = float(rng.uniform(1.8, 3.5))
            dispersion = 1.8
            promo_prob = 0.04
            season_amp = 0.16

        if eff_override is not None:
            overage = config.economics.override_overage_cost_usd
            underage = round(overage * eff_override, 4)

        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        is_promo = (rng.random(n_days) < promo_prob).astype(np.int64)
        mu = (
            base
            * (1.0 + season_amp * np.sin(2.0 * np.pi * day_idx / 365.0 + phase))
            * dow_mult[dow]
            * np.where(is_promo == 1, 1.55, 1.0)
        )

        # Gamma-Poisson (Negative Binomial) produces realistic right-skewed retail demand
        gamma_rate = rng.gamma(shape=dispersion, scale=np.clip(mu, 0.1, None) / dispersion)
        actual = rng.poisson(gamma_rate).astype(np.int64)
        if arch == "long_tail_lumpy":
            active = rng.random(n_days) < 0.55
            actual = np.where(active, actual, 0)

        sku_rows.append(
            {
                "sku_id": sku_id,
                "archetype": arch,
                "unit_price_usd": round(price, 2),
                "underage_cost_usd": round(underage, 4),
                "overage_cost_usd": round(overage, 4),
                "base_demand": round(base, 3),
            }
        )
        demand_frames.append(
            pd.DataFrame(
                {
                    "sku_id": sku_id,
                    "day_index": day_idx,
                    "sale_date": date_strs,
                    "day_of_week": dow,
                    "is_promo": is_promo,
                    "actual_demand": actual,
                }
            )
        )

    return DemandCatalog(
        skus=pd.DataFrame(sku_rows),
        demand=pd.concat(demand_frames, ignore_index=True),
    )
