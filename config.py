"""
Configuration and Calibration for Two-Country Open-Economy CBDC ABM
====================================================================

Calibration consistent with:
    - Sidrauski (1967): Money-in-utility parameters
    - Obstfeld & Rogoff (1996): Open-economy macro calibration
    - Calvo & Végh (1992): Currency substitution elasticities
    - Ize & Levy-Yeyati (2003): Dollarization parameters
    - Dornbusch (1976): Exchange rate overshooting elasticities
    - Brunnermeier & Niepelt (2019): CBDC-banking interaction

All parameters documented with economic interpretation and source range.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


# ────────────────────────────────────────────────────────────
# Scenario Definitions
# ────────────────────────────────────────────────────────────

class Scenario:
    """Enumeration of simulation scenarios."""
    NO_CBDC = "no_cbdc"
    NON_REMUNERATED_CBDC = "non_remunerated_cbdc"
    REMUNERATED_CBDC = "remunerated_cbdc"
    CBDC_FOREIGN_ACCESS = "cbdc_foreign_access"
    CBDC_FOREIGN_RESTRICTED = "cbdc_foreign_restricted"
    DOMESTIC_MONETARY_SHOCK = "domestic_monetary_shock"
    FOREIGN_INTEREST_RATE_SHOCK = "foreign_interest_rate_shock"

    ALL = [
        NO_CBDC,
        NON_REMUNERATED_CBDC,
        REMUNERATED_CBDC,
        CBDC_FOREIGN_ACCESS,
        CBDC_FOREIGN_RESTRICTED,
        DOMESTIC_MONETARY_SHOCK,
        FOREIGN_INTEREST_RATE_SHOCK,
    ]


# ────────────────────────────────────────────────────────────
# Calibration Table
# ────────────────────────────────────────────────────────────

@dataclass
class CalibrationParams:
    """
    Master calibration table.

    Each parameter includes:
        value   – baseline calibration
        range   – admissible interval for sensitivity analysis
        source  – theoretical justification

    Calibration Table
    ─────────────────────────────────────────────────────────
    Symbol   Value   Range         Source / Rationale
    ─────────────────────────────────────────────────────────
    β        0.97    [0.96, 0.99]  Discount factor (annual)
    σ        1.5     [1.0,  2.0]   CRRA risk aversion
    γ        3.0     [2.0,  5.0]   Portfolio risk aversion
    θ        0.05    [0.01, 0.10]  Liquidity preference weight
    κ        0.90    [0.80, 1.00]  Bank leverage ratio
    ψ        1.0     [0.50, 1.50]  Bank rate adjustment speed
    σ_E      0.10    [0.05, 0.15]  Exchange-rate vol (annual)
    η        0.30    [0.10, 0.50]  Trade elasticity
    α_prod   0.33    –             Capital share (Cobb-Douglas)
    ─────────────────────────────────────────────────────────
    """

    # ── Preference parameters (Sidrauski 1967) ──
    beta: float = 0.97          # Discount factor
    sigma: float = 1.5          # CRRA coefficient
    gamma_risk: float = 3.0     # Mean-variance risk aversion
    theta: float = 0.05         # Liquidity utility weight

    # ── Liquidity aggregator weights ──
    alpha_d: float = 0.50       # Weight on deposits in L_t
    alpha_c: float = 0.35       # Weight on CBDC in L_t
    alpha_m: float = 0.15       # Weight on cash in L_t

    # ── Production (Obstfeld-Rogoff 1996) ──
    alpha_prod: float = 0.33    # Capital share
    tfp_home: float = 1.0       # Home TFP
    tfp_foreign: float = 0.95   # Foreign TFP (slight asymmetry)
    depreciation: float = 0.05  # Capital depreciation rate

    # ── Banking (Brunnermeier-Niepelt 2019) ──
    kappa: float = 0.90         # Loan-to-deposit ratio
    psi: float = 1.0            # Deposit rate adjustment speed
    reserve_ratio: float = 0.10 # Reserve requirement

    # ── Exchange rate dynamics (Dornbusch 1976) ──
    sigma_E: float = 0.10       # Exchange rate volatility (annual)
    eta_trade: float = 0.30     # Trade elasticity to exchange rate
    eta_er: float = 0.005       # Exchange rate response to capital flows
    price_rigidity: float = 0.7 # Calvo price stickiness parameter

    # ── Interest rates ──
    i_star: float = 0.03        # Foreign risk-free rate
    i_policy_home: float = 0.04 # Home policy rate
    i_cbdc: float = 0.0         # CBDC remuneration rate (scenario-dep.)
    risk_premium: float = 0.02  # Country risk premium ρ_t
    global_risk_premium: float = 0.01  # Global risk premium for CBDC access

    # ── Dollarization (Ize-Levy-Yeyati 2003; Calvo-Végh 1992) ──
    omega_init: float = 0.20    # Initial dollarization share
    substitution_elasticity: float = 0.5  # Currency substitution elast.

    # ── Trade ──
    chi_export: float = 0.15    # Export scale parameter
    import_share: float = 0.20  # Import as share of GDP

    # ── CBDC policy levers ──
    cbdc_enabled: bool = False
    cbdc_remunerated: bool = False
    cbdc_foreign_access: bool = False
    foreign_access_restriction: float = 1.0  # 1 = full, 0 = none

    # ── Simulation ──
    N_agents: int = 5000        # Number of household agents per country
    T_periods: int = 200        # Simulation horizon
    T_burn: int = 200           # Burn-in periods for steady-state
    shock_period: int = 100     # Period at which shock is introduced
    n_monte_carlo: int = 100    # Monte Carlo replications
    seed: int = 42              # Master random seed

    # ── Shock magnitudes ──
    domestic_rate_shock: float = 0.02   # +200 bps
    foreign_rate_shock: float = 0.015   # +150 bps

    # ── Initial endowments ──
    init_wealth: float = 10.0
    init_capital: float = 2.0
    init_deposits: float = 3.0
    init_bonds_domestic: float = 1.0
    init_bonds_foreign: float = 1.0
    init_cash: float = 0.5
    init_cbdc: float = 0.0

    # ── Convergence ──
    ss_tolerance: float = 1e-4
    ss_max_iter: int = 10000

    def to_dict(self) -> Dict:
        """Return all parameters as dictionary."""
        return {k: v for k, v in self.__dict__.items()}


def get_scenario_config(scenario: str) -> CalibrationParams:
    """
    Return calibration for a given scenario, modifying
    the baseline as required.
    """
    cfg = CalibrationParams()

    if scenario == Scenario.NO_CBDC:
        cfg.cbdc_enabled = False
        cfg.cbdc_remunerated = False
        cfg.cbdc_foreign_access = False
        cfg.i_cbdc = 0.0

    elif scenario == Scenario.NON_REMUNERATED_CBDC:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = False
        cfg.cbdc_foreign_access = False
        cfg.i_cbdc = 0.0

    elif scenario == Scenario.REMUNERATED_CBDC:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = True
        cfg.cbdc_foreign_access = False
        cfg.i_cbdc = 0.02  # 200 bps remuneration

    elif scenario == Scenario.CBDC_FOREIGN_ACCESS:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = True
        cfg.cbdc_foreign_access = True
        cfg.foreign_access_restriction = 1.0
        cfg.i_cbdc = 0.02

    elif scenario == Scenario.CBDC_FOREIGN_RESTRICTED:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = True
        cfg.cbdc_foreign_access = True
        cfg.foreign_access_restriction = 0.3  # Partial restriction
        cfg.i_cbdc = 0.02

    elif scenario == Scenario.DOMESTIC_MONETARY_SHOCK:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = True
        cfg.cbdc_foreign_access = False
        cfg.i_cbdc = 0.02
        # Shock applied in simulation at shock_period

    elif scenario == Scenario.FOREIGN_INTEREST_RATE_SHOCK:
        cfg.cbdc_enabled = True
        cfg.cbdc_remunerated = True
        cfg.cbdc_foreign_access = False
        cfg.i_cbdc = 0.02
        # Shock applied in simulation at shock_period

    return cfg


def print_calibration_table(cfg: CalibrationParams) -> str:
    """Print a formatted calibration table for publication."""
    lines = [
        "=" * 70,
        "CALIBRATION TABLE",
        "=" * 70,
        f"{'Parameter':<30} {'Symbol':<10} {'Value':<10} {'Range':<15}",
        "-" * 70,
        f"{'Discount factor':<30} {'β':<10} {cfg.beta:<10.3f} {'[0.96,0.99]':<15}",
        f"{'CRRA coefficient':<30} {'σ':<10} {cfg.sigma:<10.3f} {'[1.0, 2.0]':<15}",
        f"{'Risk aversion (portfolio)':<30} {'γ':<10} {cfg.gamma_risk:<10.3f} {'[2.0, 5.0]':<15}",
        f"{'Liquidity preference':<30} {'θ':<10} {cfg.theta:<10.4f} {'[0.01,0.10]':<15}",
        f"{'Deposit weight in L':<30} {'α_d':<10} {cfg.alpha_d:<10.3f} {'–':<15}",
        f"{'CBDC weight in L':<30} {'α_c':<10} {cfg.alpha_c:<10.3f} {'–':<15}",
        f"{'Cash weight in L':<30} {'α_m':<10} {cfg.alpha_m:<10.3f} {'–':<15}",
        f"{'Capital share':<30} {'α':<10} {cfg.alpha_prod:<10.3f} {'–':<15}",
        f"{'Home TFP':<30} {'A_H':<10} {cfg.tfp_home:<10.3f} {'–':<15}",
        f"{'Foreign TFP':<30} {'A_F':<10} {cfg.tfp_foreign:<10.3f} {'–':<15}",
        f"{'Depreciation':<30} {'δ':<10} {cfg.depreciation:<10.3f} {'–':<15}",
        f"{'Loan-to-deposit ratio':<30} {'κ':<10} {cfg.kappa:<10.3f} {'[0.80,1.00]':<15}",
        f"{'Rate adjustment speed':<30} {'ψ':<10} {cfg.psi:<10.3f} {'[0.50,1.50]':<15}",
        f"{'Reserve requirement':<30} {'rr':<10} {cfg.reserve_ratio:<10.3f} {'–':<15}",
        f"{'Exchange rate volatility':<30} {'σ_E':<10} {cfg.sigma_E:<10.3f} {'[0.05,0.15]':<15}",
        f"{'Trade elasticity':<30} {'η':<10} {cfg.eta_trade:<10.3f} {'[0.10,0.50]':<15}",
        f"{'ER capital flow response':<30} {'η_er':<10} {cfg.eta_er:<10.5f} {'–':<15}",
        f"{'Price rigidity (Calvo)':<30} {'φ':<10} {cfg.price_rigidity:<10.3f} {'–':<15}",
        f"{'Foreign risk-free rate':<30} {'i*':<10} {cfg.i_star:<10.4f} {'–':<15}",
        f"{'Home policy rate':<30} {'i_H':<10} {cfg.i_policy_home:<10.4f} {'–':<15}",
        f"{'CBDC rate':<30} {'i_c':<10} {cfg.i_cbdc:<10.4f} {'–':<15}",
        f"{'Country risk premium':<30} {'ρ':<10} {cfg.risk_premium:<10.4f} {'–':<15}",
        f"{'Init dollarization':<30} {'ω_0':<10} {cfg.omega_init:<10.3f} {'–':<15}",
        f"{'Export scale':<30} {'χ':<10} {cfg.chi_export:<10.3f} {'–':<15}",
        f"{'Import share':<30} {'m':<10} {cfg.import_share:<10.3f} {'–':<15}",
        "-" * 70,
        f"{'N agents':<30} {'N':<10} {cfg.N_agents:<10d}",
        f"{'T periods':<30} {'T':<10} {cfg.T_periods:<10d}",
        f"{'Monte Carlo runs':<30} {'MC':<10} {cfg.n_monte_carlo:<10d}",
        f"{'Random seed':<30} {'seed':<10} {cfg.seed:<10d}",
        "=" * 70,
    ]
    return "\n".join(lines)
