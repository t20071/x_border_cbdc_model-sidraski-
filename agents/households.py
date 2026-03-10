"""
Household Agents
================

Theoretical basis:
    - Sidrauski (1967): Money-in-utility function
    - Calvo & Végh (1992): Currency substitution
    - Ize & Levy-Yeyati (2003): Financial dollarization & portfolio choice
    - Obstfeld & Rogoff (1996): Open-economy household problem

Each household i in country c solves:

    max  Σ_t β^t [ C_{i,t}^{1-σ} / (1-σ)  +  θ ln(L_{i,t}) ]

subject to the budget constraint:

    W_{i,t+1} = (1 + r_t^w) W_{i,t} + Y_{i,t} - C_{i,t} - T_{i,t}

where the weighted portfolio return r_t^w depends on asset allocation.

Liquidity aggregator:
    L_{i,t} = α_d D_{i,t} + α_c CBDC_{i,t} + α_m M_{i,t}

Portfolio allocation follows mean-variance optimization across:
    - Domestic deposits (return i_d)
    - CBDC (return i_c)
    - Foreign bonds (return i* + E[ΔE/E])
    - Domestic bonds (return i_policy)
    - Cash (return 0)

Dollarization index:
    ω_{i,t} = F_{i,t} / W_{i,t}
"""

import numpy as np
from config import CalibrationParams


class Households:
    """
    Vectorized household sector for one country.

    All state variables are (N,) arrays for computational efficiency.
    """

    def __init__(self, cfg: CalibrationParams, country: str, rng: np.random.Generator):
        """
        Parameters
        ----------
        cfg : CalibrationParams
            Model calibration.
        country : str
            'home' or 'foreign'.
        rng : np.random.Generator
            Reproducible random number generator.
        """
        self.cfg = cfg
        self.country = country
        self.rng = rng
        self.N = cfg.N_agents

        # ── State variables (N,) arrays ──
        self.wealth = np.full(self.N, cfg.init_wealth)
        self.deposits = np.full(self.N, cfg.init_deposits)
        self.cbdc = np.full(self.N, cfg.init_cbdc)
        self.bonds_domestic = np.full(self.N, cfg.init_bonds_domestic)
        self.bonds_foreign = np.full(self.N, cfg.init_bonds_foreign)
        self.cash = np.full(self.N, cfg.init_cash)
        self.consumption = np.zeros(self.N)
        self.labor_supply = np.ones(self.N)  # Normalized

        # ── Derived ──
        self.dollarization = np.full(self.N, cfg.omega_init)
        self.utility = np.zeros(self.N)
        self.liquidity = np.zeros(self.N)

        # ── Idiosyncratic heterogeneity ──
        # Small dispersion around mean for realism
        noise = 1.0 + 0.05 * self.rng.standard_normal(self.N)
        noise = np.clip(noise, 0.8, 1.2)
        self.wealth *= noise
        self.deposits *= noise
        self.cash *= noise

        self._rebalance_wealth()

    # ────────────────────────────────────────────────────
    # Core economic decisions
    # ────────────────────────────────────────────────────

    def compute_liquidity(self) -> np.ndarray:
        """
        Liquidity aggregator (Sidrauski 1967):
            L_t = α_d D_t + α_c CBDC_t + α_m M_t
        """
        cfg = self.cfg
        self.liquidity = (cfg.alpha_d * self.deposits
                          + cfg.alpha_c * self.cbdc
                          + cfg.alpha_m * self.cash)
        # Floor to avoid log(0)
        self.liquidity = np.maximum(self.liquidity, 1e-10)
        return self.liquidity

    def compute_utility(self) -> np.ndarray:
        """
        Period utility (money-in-utility, Sidrauski 1967):
            U_t = C_t^{1-σ} / (1-σ)  +  θ ln(L_t)

        For σ = 1, use U_t = ln(C_t) + θ ln(L_t).
        """
        cfg = self.cfg
        C = np.maximum(self.consumption, 1e-10)
        L = self.compute_liquidity()

        if np.isclose(cfg.sigma, 1.0):
            u_c = np.log(C)
        else:
            u_c = C ** (1.0 - cfg.sigma) / (1.0 - cfg.sigma)

        u_l = cfg.theta * np.log(L)
        self.utility = u_c + u_l
        return self.utility

    def optimal_consumption(self, wage: float, income: np.ndarray,
                            interest_rate: float) -> np.ndarray:
        """
        Euler-equation-consistent consumption rule:
            C_t = (1 - s_t) * disposable_income

        where the savings rate s_t follows from the Euler equation:
            C_{t+1}/C_t = (β (1+r))^{1/σ}

        We approximate the savings rate as:
            s_t = 1 - 1 / (β (1+r))^{1/σ}
        clamped to [0.05, 0.50].
        """
        cfg = self.cfg
        gross_r = 1.0 + interest_rate
        growth_factor = (cfg.beta * gross_r) ** (1.0 / cfg.sigma)
        savings_rate = np.clip(1.0 - 1.0 / growth_factor, 0.05, 0.50)

        disposable = wage * self.labor_supply + income
        self.consumption = np.maximum((1.0 - savings_rate) * disposable, 1e-6)
        return self.consumption

    def portfolio_allocation(self, i_deposit: float, i_cbdc: float,
                             i_policy: float, i_foreign: float,
                             expected_depreciation: float,
                             exchange_rate_vol: float,
                             cbdc_enabled: bool,
                             foreign_access: bool,
                             foreign_restriction: float) -> None:
        """
        Mean-variance portfolio allocation (Ize & Levy-Yeyati 2003).

        Assets: deposits, CBDC, domestic bonds, foreign bonds, cash.

        The foreign bond share (dollarization) follows:
            ω_t = (i* + E[ΔE/E] - i_dom) / (γ σ_E²)

        where i_dom = max(i_d, i_c) if CBDC is available.

        Remaining wealth is split across deposits, CBDC, bonds, cash
        using return-weighted allocation.
        """
        cfg = self.cfg

        # ── Effective domestic return (modified UIP, Brunnermeier-Niepelt) ──
        if cbdc_enabled:
            i_dom = max(i_deposit, i_cbdc)
        else:
            i_dom = i_deposit

        # ── Foreign bond share (dollarization index) ──
        # ω = (i* + E[ΔE/E] - i_dom) / (γ σ_E²)
        vol_sq = max(exchange_rate_vol ** 2, 1e-8)
        omega = (i_foreign + expected_depreciation - i_dom) / (cfg.gamma_risk * vol_sq)
        # Add idiosyncratic noise
        omega_noise = omega + 0.02 * self.rng.standard_normal(self.N)
        omega_noise = np.clip(omega_noise, 0.0, 0.8)  # Bounded
        self.dollarization = omega_noise

        # ── Allocate wealth ──
        W = np.maximum(self.wealth, 1e-6)

        # Foreign bonds
        self.bonds_foreign = self.dollarization * W

        # Remaining domestic wealth
        domestic_W = W - self.bonds_foreign

        # Return-weighted allocation of domestic assets
        # Normalize returns to get shares
        returns = np.array([
            max(i_deposit, 0.001),
            max(i_cbdc, 0.001) if cbdc_enabled else 0.0,
            max(i_policy, 0.001),
            0.001,  # Cash (near-zero but positive for liquidity)
        ])
        shares = returns / (returns.sum() + 1e-10)

        # Deposits
        self.deposits = shares[0] * domestic_W

        # CBDC
        if cbdc_enabled:
            self.cbdc = shares[1] * domestic_W
            # Foreign agents face access restriction
            if self.country == 'foreign' and foreign_access:
                self.cbdc *= foreign_restriction
        else:
            self.cbdc = np.zeros(self.N)

        # Domestic bonds
        self.bonds_domestic = shares[2] * domestic_W

        # Cash (residual, ensures budget constraint)
        self.cash = domestic_W - self.deposits - self.cbdc - self.bonds_domestic
        self.cash = np.maximum(self.cash, 0.0)

    def update_wealth(self, i_deposit: float, i_cbdc: float,
                      i_policy: float, i_foreign: float,
                      exchange_rate_change: float,
                      wage: float, profits: float,
                      taxes: float) -> None:
        """
        Budget constraint / wealth accumulation:

        W_{t+1} = (1+i_d)D_t + (1+i_c)CBDC_t + (1+i_pol)B_t
                  + (1+i*)(1+ΔE/E)F_t + M_t
                  + w L_t + π_t - C_t - T_t
        """
        # Asset returns
        dep_return = self.deposits * (1.0 + i_deposit)
        cbdc_return = self.cbdc * (1.0 + i_cbdc)
        bond_return = self.bonds_domestic * (1.0 + i_policy)
        foreign_return = self.bonds_foreign * (1.0 + i_foreign) * (1.0 + exchange_rate_change)
        cash_return = self.cash  # No return

        # Labor + profit income
        labor_income = wage * self.labor_supply
        profit_income = profits  # Scalar distributed equally

        # New wealth
        self.wealth = (dep_return + cbdc_return + bond_return
                       + foreign_return + cash_return
                       + labor_income + profit_income
                       - self.consumption - taxes)
        self.wealth = np.maximum(self.wealth, 1e-4)

    # ────────────────────────────────────────────────────
    # Helpers
    # ────────────────────────────────────────────────────

    def _rebalance_wealth(self) -> None:
        """Ensure asset components sum to total wealth."""
        total_assets = (self.deposits + self.cbdc + self.bonds_domestic
                        + self.bonds_foreign + self.cash)
        ratio = np.where(total_assets > 1e-10,
                         self.wealth / total_assets, 1.0)
        self.deposits *= ratio
        self.cbdc *= ratio
        self.bonds_domestic *= ratio
        self.bonds_foreign *= ratio
        self.cash *= ratio

    def aggregate(self) -> dict:
        """Return aggregate (mean) statistics."""
        return {
            'consumption': float(np.mean(self.consumption)),
            'wealth': float(np.mean(self.wealth)),
            'deposits': float(np.mean(self.deposits)),
            'cbdc': float(np.mean(self.cbdc)),
            'bonds_domestic': float(np.mean(self.bonds_domestic)),
            'bonds_foreign': float(np.mean(self.bonds_foreign)),
            'cash': float(np.mean(self.cash)),
            'dollarization': float(np.mean(self.dollarization)),
            'utility': float(np.mean(self.utility)),
            'liquidity': float(np.mean(self.liquidity)),
            'deposit_share': float(np.mean(self.deposits / np.maximum(self.wealth, 1e-10))),
            'cbdc_share': float(np.mean(self.cbdc / np.maximum(self.wealth, 1e-10))),
            'foreign_share': float(np.mean(self.bonds_foreign / np.maximum(self.wealth, 1e-10))),
            'cash_share': float(np.mean(self.cash / np.maximum(self.wealth, 1e-10))),
        }
