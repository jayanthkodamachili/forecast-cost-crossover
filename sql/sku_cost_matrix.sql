-- Compute training-only ABC-XYZ SKU segmentation and newsvendor critical fractiles
-- q* = underage_cost / (underage_cost + overage_cost) in ANSI window SQL.

WITH sku_train AS (
    SELECT
        d.sku_id,
        c.archetype,
        c.unit_price_usd,
        c.underage_cost_usd,
        c.overage_cost_usd,
        SUM(d.actual_demand * c.unit_price_usd) AS train_revenue,
        AVG(CAST(d.actual_demand AS REAL)) AS mean_demand,
        AVG(CAST(d.actual_demand * d.actual_demand AS REAL)) AS mean_sq_demand
    FROM daily_demand AS d
    INNER JOIN sku_catalog AS c
        ON c.sku_id = d.sku_id
    WHERE d.day_index < :train_days
    GROUP BY
        d.sku_id,
        c.archetype,
        c.unit_price_usd,
        c.underage_cost_usd,
        c.overage_cost_usd
),
ranked AS (
    SELECT
        sku_id,
        archetype,
        underage_cost_usd,
        overage_cost_usd,
        ROUND(underage_cost_usd / overage_cost_usd, 4) AS cost_ratio,
        ROUND(
            underage_cost_usd / (underage_cost_usd + overage_cost_usd),
            4
        ) AS critical_fractile,
        train_revenue,
        mean_demand,
        CASE
            WHEN mean_sq_demand - (mean_demand * mean_demand) > 0
            THEN SQRT(mean_sq_demand - (mean_demand * mean_demand))
            ELSE 0.0
        END AS std_demand,
        SUM(train_revenue) OVER (
            ORDER BY train_revenue DESC, sku_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) / NULLIF(SUM(train_revenue) OVER (), 0.0) AS cum_rev_share
    FROM sku_train
)
SELECT
    sku_id,
    archetype,
    underage_cost_usd,
    overage_cost_usd,
    cost_ratio,
    critical_fractile,
    ROUND(train_revenue, 2) AS train_revenue,
    ROUND(CASE WHEN mean_demand > 0 THEN std_demand / mean_demand ELSE 9.99 END, 4) AS demand_cv,
    CASE
        WHEN cum_rev_share <= :abc_a_cutoff THEN 'A'
        WHEN cum_rev_share <= :abc_b_cutoff THEN 'B'
        ELSE 'C'
    END AS abc_tier,
    CASE
        WHEN mean_demand > 0 AND (std_demand / mean_demand) <= :xyz_x_cv_max THEN 'X'
        WHEN mean_demand > 0 AND (std_demand / mean_demand) <= :xyz_y_cv_max THEN 'Y'
        ELSE 'Z'
    END AS xyz_tier
FROM ranked
ORDER BY train_revenue DESC, sku_id ASC;
