"""
Firm Agents
===========

Theoretical basis:
    - Obstfeld & Rogoff (1996): Open-economy production and trade
    - Dornbusch (1976): Exchange rate effects on trade flows

Production function (Cobb-Douglas):
    Y_t = A K_t^α L_t^{1-α}

Export function:
    X_t = χ E_t^η

Import function:
    IM_t = m * Y_t^* / E_t^η

Trade balance:
    TB_t = X_t - IM_t

The trade balance drives net capital flows which affect the
exchange rate through the Dornbusch overshooting mechanism.
"""

import numpy as np
from config import CalibrationParams


class Firms:
    """
    Representative firm sector for one country.

    Manages production, trade, and factor payments.
    """

    def __init__(self, cfg: CalibrationParams, country: str, rng: np.random.Generator):
        """
        Parameters
        ----------
        cfg : CalibrationParams
        country : str
            'home' or 'foreign'
        rng : np.random.Generator
        """
        self.cfg = cfg
        self.country = country
        self.rng = rng

        # ── State variables ──
        tfp = cfg.tfp_home if country == 'home' else cfg.tfp_foreign
        self.tfp = tfp
        self.capital = cfg.init_capital
        self.labor = 1.0  # Normalized aggregate labor
        self.output = 0.0
        self.wage = 0.0
        self.rental_rate = 0.0
        self.profits = 0.0

        # ── Trade ──
        self.exports = 0.0
        self.imports = 0.0
        self.trade_balance = 0.0

        # ── Price level (for Calvo stickiness) ──
        self.price_level = 1.0
        self.target_price = 1.0

        # Initialize production
        self._produce()

    def _produce(self) -> None:
        """
        Cobb-Douglas production:
            Y = A K^α L^{1-α}
        """
        alpha = self.cfg.alpha_prod
        self.output = self.tfp * (self.capital ** alpha) * (self.labor ** (1.0 - alpha))
        self.output = max(self.output, 1e-6)

    def step(self, exchange_rate: float, foreign_output: float,
             aggregate_labor: float, interest_rate: float,
             deterministic: bool = False) -> None:
        """
        Advance the firm sector by one period.

        Parameters
        ----------
        exchange_rate : float
            Current exchange rate E_t (units of foreign per domestic).
        foreign_output : float
            Output of the other country.
        aggregate_labor : float
            Total labor supplied by households.
        interest_rate : float
            Cost of capital financing.
        """
        cfg = self.cfg
        self.labor = max(aggregate_labor, 0.01)

        # ── Production ──
        self._produce()

        # ── Factor prices (competitive markets) ──
        alpha = cfg.alpha_prod
        # Marginal product of capital
        self.rental_rate = alpha * self.output / max(self.capital, 1e-6)
        # Marginal product of labor → wage
        self.wage = (1.0 - alpha) * self.output / self.labor

        # ── Capital accumulation ──
        investment = max(self.rental_rate - cfg.depreciation, 0.0) * self.capital * 0.3
        self.capital = (1.0 - cfg.depreciation) * self.capital + investment
        self.capital = max(self.capital, 0.5)

        # ── Trade flows (Obstfeld-Rogoff, Dornbusch) ──
        if self.country == 'home':
            # Exports increase with depreciation (higher E)
            self.exports = cfg.chi_export * (exchange_rate ** cfg.eta_trade) * self.output
            # Imports depend on foreign output and appreciate with lower E
            self.imports = cfg.import_share * foreign_output / max(exchange_rate ** cfg.eta_trade, 1e-6)
        else:
            # For foreign country, E is inverted
            inv_E = 1.0 / max(exchange_rate, 1e-6)
            self.exports = cfg.chi_export * (inv_E ** cfg.eta_trade) * self.output
            self.imports = cfg.import_share * foreign_output * (exchange_rate ** cfg.eta_trade)

        self.trade_balance = self.exports - self.imports

        # ── Profits (distributed to households) ──
        total_factor_cost = self.wage * self.labor + self.rental_rate * self.capital
        self.profits = max(self.output - total_factor_cost, 0.0)

        # ── Price adjustment with Calvo stickiness ──
        # Target price moves with money/output ratio; actual adjusts slowly
        self.target_price = 1.0 + 0.02 * (interest_rate - cfg.i_star)
        self.price_level += (1.0 - cfg.price_rigidity) * (self.target_price - self.price_level)
        # Small stochastic shock (suppressed in deterministic mode)
        if not deterministic:
            self.price_level *= (1.0 + 0.002 * self.rng.standard_normal())
        self.price_level = max(self.price_level, 0.5)

    def aggregate(self) -> dict:
        """Return aggregate statistics."""
        return {
            'output': self.output,
            'capital': self.capital,
            'wage': self.wage,
            'rental_rate': self.rental_rate,
            'profits': self.profits,
            'exports': self.exports,
            'imports': self.imports,
            'trade_balance': self.trade_balance,
            'price_level': self.price_level,
            'tfp': self.tfp,
        }
