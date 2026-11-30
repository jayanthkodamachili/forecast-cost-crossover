"""SQLite3 execution engine running PostgreSQL-compatible SKU cost-matrix SQL.

Exists to compute training-only ABC-XYZ tiers and newsvendor critical fractiles
through the committed ANSI SQL files under sql/ rather than duplicating business
rules in ad-hoc DataFrame mutations.
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd

from forecast_cost_crossover.catalog import DemandCatalog
from forecast_cost_crossover.config import CrossoverConfig, CrossoverValidationError

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def _connect(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.create_function("SQRT", 1, lambda x: math.sqrt(x) if x is not None and x >= 0 else 0.0)
    return conn


def _read_sql(filename: str) -> str:
    p = SQL_DIR / filename
    if not p.exists():
        raise CrossoverValidationError(f"Required SQL file missing: {p}")
    return p.read_text(encoding="utf-8")


def build_cost_matrix_via_sql(
    catalog: DemandCatalog,
    config: CrossoverConfig,
    db_path: str | Path = ":memory:",
) -> pd.DataFrame:
    """Load catalog into SQL and return training-only ABC-XYZ tiers and critical fractiles."""
    if catalog.skus.empty or catalog.demand.empty:
        raise CrossoverValidationError("DemandCatalog must contain non-empty skus and demand")

    conn = _connect(db_path)
    try:
        conn.executescript(_read_sql("schema.sql"))
        catalog.skus.to_sql("sku_catalog", conn, if_exists="append", index=False)
        catalog.demand.to_sql("daily_demand", conn, if_exists="append", index=False)
        matrix = pd.read_sql_query(
            _read_sql("sku_cost_matrix.sql"),
            conn,
            params={
                "train_days": config.catalog.train_days,
                "abc_a_cutoff": config.abc_xyz.abc_a_cutoff,
                "abc_b_cutoff": config.abc_xyz.abc_b_cutoff,
                "xyz_x_cv_max": config.abc_xyz.xyz_x_cv_max,
                "xyz_y_cv_max": config.abc_xyz.xyz_y_cv_max,
            },
        )
    finally:
        conn.close()

    return matrix
