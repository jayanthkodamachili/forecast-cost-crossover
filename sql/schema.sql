-- PostgreSQL and SQLite3 compatible relational schema for SKU economics
-- and daily demand observations used in asymmetric cost-crossover audits.

CREATE TABLE IF NOT EXISTS sku_catalog (
    sku_id              TEXT PRIMARY KEY,
    archetype           TEXT NOT NULL,
    unit_price_usd      REAL NOT NULL CHECK (unit_price_usd > 0),
    underage_cost_usd   REAL NOT NULL CHECK (underage_cost_usd > 0),
    overage_cost_usd    REAL NOT NULL CHECK (overage_cost_usd > 0),
    base_demand         REAL NOT NULL CHECK (base_demand > 0)
);

CREATE TABLE IF NOT EXISTS daily_demand (
    sku_id          TEXT NOT NULL REFERENCES sku_catalog(sku_id),
    day_index       INTEGER NOT NULL CHECK (day_index >= 0),
    sale_date       TEXT NOT NULL,
    day_of_week     INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),
    is_promo        INTEGER NOT NULL CHECK (is_promo IN (0, 1)),
    actual_demand   INTEGER NOT NULL CHECK (actual_demand >= 0),
    PRIMARY KEY (sku_id, day_index)
);

CREATE INDEX IF NOT EXISTS idx_demand_sku_day
    ON daily_demand (sku_id, day_index);
