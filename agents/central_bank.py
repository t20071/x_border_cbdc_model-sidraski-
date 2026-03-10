"""
Central Bank
=============

The central bank sets:
    1. Policy interest rate i_t
    2. CBDC remuneration rate i_t^c
    3. CBDC supply parameters
    4. Foreign access restriction parameter

Monetary policy follows a Taylor-type rule:
    i_t = i_bar + φ_π (π_t - π*) + φ_y (y_t - y*)

The CBDC rate can vary independently of the policy rate,
creating the modified arbitrage condition tested in this model.

Foreign access restriction ∈ [0, 1]:
    0 = full restriction (no foreign CBDC holding)
    1 = full access
"""

import numpy as np
from config import CalibrationParams


class CentralBank:
    """
    Central bank for one country.
    """

    def __init__(self, cfg: CalibrationParams, country: str, rng: np.random.Generator):
        self.cfg = cfg
        self.country = country
        self.rng = rng

        # ── Policy instruments ──
        self.policy_rate = cfg.i_policy_home if country == 'home' else cfg.i_star
        self.cbdc_rate = cfg.i_cbdc
        self.foreign_access_restriction = cfg.foreign_access_restriction

        # ── State ──
        self.cbdc_supply = 0.0  # Endogenous
        self.reserves_foreign = 1.0  # Foreign reserve stock (normalized)
        self.inflation_target = 0.02
        self.output_gap_target = 0.0

        # ── Taylor rule coefficients ──
        self.phi_pi = 1.5   # Inflation response (Taylor principle)
        self.phi_y = 0.5    # Output gap response

        # ── Persistent shock additive term ──
        self.rate_shock = 0.0

        # ── Tracking ──
        self.inflation = 0.02
        self.output_gap = 0.0

    def set_cbdc_policy(self, cbdc_enabled: bool, cbdc_remunerated: bool,
                        cbdc_rate: float, foreign_access: bool,
                        foreign_restriction: float) -> None:
        """Configure CBDC policy parameters."""
        self.cbdc_enabled = cbdc_enabled
        self.cbdc_remunerated = cbdc_remunerated
        self.cbdc_rate = cbdc_rate if cbdc_remunerated else 0.0
        self.foreign_access = foreign_access
        self.foreign_access_restriction = foreign_restriction if foreign_access else 0.0

    def step(self, price_level: float, prev_price_level: float,
             output: float, potential_output: float,
             aggregate_cbdc: float,
             net_capital_outflows: float) -> None:
        """
        Update central bank policy for one period.

        Parameters
        ----------
        price_level : float
        prev_price_level : float
        output : float
        potential_output : float
        aggregate_cbdc : float
            Total CBDC in circulation.
        net_capital_outflows : float
        """
        # ── Inflation ──
        if prev_price_level > 1e-6:
            self.inflation = (price_level - prev_price_level) / prev_price_level
        else:
            self.inflation = 0.0

        # ── Output gap ──
        if potential_output > 1e-6:
            self.output_gap = (output - potential_output) / potential_output
        else:
            self.output_gap = 0.0

        # ── Taylor rule ──
        # i_t = i_bar + φ_π(π - π*) + φ_y(ŷ) + shock
        baseline = self.cfg.i_policy_home if self.country == 'home' else self.cfg.i_star
        self.policy_rate = (baseline
                            + self.phi_pi * (self.inflation - self.inflation_target)
                            + self.phi_y * self.output_gap
                            + self.rate_shock)
        self.policy_rate = np.clip(self.policy_rate, 0.0, 0.20)  # ZLB and cap

        # Shock decays slowly (AR(1) persistence)
        self.rate_shock *= 0.95

        # ── CBDC supply is demand-determined ──
        self.cbdc_supply = aggregate_cbdc

        # ── Foreign reserve dynamics ──
        # Reserves absorb capital outflows
        self.reserves_foreign -= 0.01 * net_capital_outflows
        self.reserves_foreign = max(self.reserves_foreign, 0.1)

    def apply_shock(self, shock_type: str, magnitude: float) -> None:
        """
        Apply an exogenous monetary policy shock.

        Parameters
        ----------
        shock_type : str
            'domestic_rate' or 'foreign_rate'
        magnitude : float
            Size of the shock (e.g. +0.02 for 200bps).
        """
        if shock_type == 'domestic_rate':
            self.rate_shock += magnitude  # Persistent additive shock
        elif shock_type == 'foreign_rate':
            self.rate_shock += magnitude  # Persistent additive shock

    def aggregate(self) -> dict:
        """Return aggregate statistics."""
        return {
            'policy_rate': self.policy_rate,
            'cbdc_rate': self.cbdc_rate,
            'cbdc_supply': self.cbdc_supply,
            'foreign_reserves': self.reserves_foreign,
            'inflation': self.inflation,
            'output_gap': self.output_gap,
            'foreign_access_restriction': self.foreign_access_restriction,
        }
