"""
Commercial Banks
================

Theoretical basis:
    - Brunnermeier & Niepelt (2019): CBDC impact on banking intermediation
    - Diamond & Dybvig (1983): Banking fundamentals

Banks collect deposits, maintain reserves, and extend loans.

Balance sheet:
    Assets:  Loans L_t + Reserves R_t
    Liabs:   Deposits D_t + Central bank borrowing CB_t

Loan supply:
    L_t = κ D_t

Deposit rate adjustment:
    i_t^d = i_star + ψ (D_target - D_t) / D_target

When CBDC is introduced, deposit outflows reduce D_t,
forcing banks to:
    1. Raise deposit rates (compete with CBDC)
    2. Reduce lending
    3. Seek central bank funding

This captures the Brunnermeier-Niepelt mechanism where
CBDC shifts the composition of central bank liabilities
without necessarily reducing total intermediation — but
only if the central bank provides offsetting lending.
"""

import numpy as np
from config import CalibrationParams


class CommercialBanks:
    """
    Aggregate commercial banking sector for one country.
    """

    def __init__(self, cfg: CalibrationParams, country: str, rng: np.random.Generator):
        self.cfg = cfg
        self.country = country
        self.rng = rng

        # ── Balance sheet ──
        self.deposits = cfg.init_deposits * cfg.N_agents
        self.deposit_target = self.deposits  # Steady-state target
        self.loans = cfg.kappa * self.deposits
        self.reserves = cfg.reserve_ratio * self.deposits
        self.cb_borrowing = 0.0  # Central bank lending facility

        # ── Rates ──
        self.deposit_rate = cfg.i_policy_home - 0.01  # Spread below policy
        self.lending_rate = cfg.i_policy_home + 0.02  # Spread above policy

        # ── Profitability ──
        self.net_interest_income = 0.0
        self.profit = 0.0

        # ── CBDC displacement tracking ──
        self.cbdc_displacement = 0.0  # Deposits lost to CBDC

    def step(self, aggregate_deposits: float, aggregate_cbdc: float,
             policy_rate: float, cbdc_rate: float,
             cbdc_enabled: bool) -> None:
        """
        Update banking sector for one period.

        Parameters
        ----------
        aggregate_deposits : float
            Total household deposits (from households.aggregate).
        aggregate_cbdc : float
            Total CBDC holdings.
        policy_rate : float
            Central bank policy rate.
        cbdc_rate : float
            CBDC remuneration rate.
        cbdc_enabled : bool
            Whether CBDC is active.
        """
        cfg = self.cfg

        # ── Update deposits ──
        self.deposits = max(aggregate_deposits, 1.0)

        # ── CBDC displacement (Brunnermeier-Niepelt 2019) ──
        if cbdc_enabled:
            self.cbdc_displacement = aggregate_cbdc
        else:
            self.cbdc_displacement = 0.0

        # ── Deposit rate adjustment ──
        # Banks compete with CBDC by adjusting deposit rate
        # i_d = i* + ψ (D_target - D_t) / D_target
        deposit_gap = (self.deposit_target - self.deposits) / max(self.deposit_target, 1.0)
        self.deposit_rate = policy_rate - 0.01 + cfg.psi * deposit_gap

        # If CBDC is remunerated, deposit rate must at least match
        if cbdc_enabled and cbdc_rate > 0:
            self.deposit_rate = max(self.deposit_rate, cbdc_rate + 0.005)

        # Bounds
        self.deposit_rate = np.clip(self.deposit_rate, 0.0, policy_rate + 0.05)

        # ── Lending ──
        self.reserves = cfg.reserve_ratio * self.deposits
        loanable = self.deposits - self.reserves
        self.loans = cfg.kappa * loanable

        # ── If deposits drop below target, borrow from central bank ──
        if self.deposits < 0.8 * self.deposit_target:
            shortfall = 0.8 * self.deposit_target - self.deposits
            self.cb_borrowing = shortfall * 0.5  # Partial offset
            self.loans += self.cb_borrowing * cfg.kappa * 0.5
        else:
            self.cb_borrowing = max(self.cb_borrowing * 0.9, 0.0)  # Gradual unwind

        # ── Lending rate ──
        self.lending_rate = self.deposit_rate + 0.025  # NIM spread

        # ── Profitability ──
        interest_earned = self.lending_rate * self.loans
        interest_paid = self.deposit_rate * self.deposits
        cb_cost = (policy_rate + 0.005) * self.cb_borrowing
        self.net_interest_income = interest_earned - interest_paid - cb_cost
        self.profit = max(self.net_interest_income, 0.0)

    def aggregate(self) -> dict:
        """Return aggregate statistics."""
        return {
            'deposits': self.deposits,
            'loans': self.loans,
            'reserves': self.reserves,
            'cb_borrowing': self.cb_borrowing,
            'deposit_rate': self.deposit_rate,
            'lending_rate': self.lending_rate,
            'net_interest_income': self.net_interest_income,
            'profit': self.profit,
            'cbdc_displacement': self.cbdc_displacement,
            'deposit_target': self.deposit_target,
        }
