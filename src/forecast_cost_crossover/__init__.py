"""Public package surface for forecast-cost-crossover.

Exposes YAML policy validation, seeded multi-archetype demand generation, SQL
cost-matrix computation, symmetric vs. newsvendor quantile forecasting, and
asymmetric inventory cost auditing.
"""

from forecast_cost_crossover.config import CrossoverConfig, CrossoverValidationError, load_policy

__all__ = ["CrossoverConfig", "CrossoverValidationError", "load_policy"]
__version__ = "1.0.0"
