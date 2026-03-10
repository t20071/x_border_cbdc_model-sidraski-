"""
Publication-Quality Figure Generator
======================================

Produces five figures matching the style of IRF plots from
published CBDC macro papers (e.g., Barrdear & Kumhof 2022,
Assenmacher et al. 2023):

    Figure 1: 4×4 IRF grid – Expansionary monetary policy shock
              (Full model vs Model with only cash)
    Figure 2: 4×4 IRF grid – Foreign interest rate shock
              (Full model vs Model with only cash)
    Figure 3: Trade flow comparison across CBDC designs
    Figure 4: Portfolio composition and dollarization dynamics
    Figure 5: Welfare bar chart across CBDC designs

Style: solid line = "Full model" (with CBDC)
       dashed + circle markers = "Model with only cash" (no CBDC)
       Deviations from steady state, 20 periods post-shock.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.ticker as mticker
from typing import Dict, List, Optional, Tuple
from config import CalibrationParams, Scenario


# ─────────────────────────────────────────────────────────
# Global style settings (publication quality)
# ─────────────────────────────────────────────────────────

def _set_publication_style():
    """Configure matplotlib for publication-quality output."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 0.8,
        'lines.linewidth': 1.5,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'text.usetex': False,
    })


def _compute_ss_deviation(scenario_data: Dict, baseline_ss: Dict,
                          var: str, cfg: CalibrationParams,
                          n_post: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute deviation from steady state for a variable, starting
    from the shock period.

    Returns (t_axis, deviation_from_ss) where deviation is in
    percentage points or absolute deviation depending on variable.
    """
    if var not in scenario_data:
        return np.arange(n_post), np.zeros(n_post)

    mean_series = scenario_data[var]['mean']
    shock = cfg.shock_period
    end = min(shock + n_post, len(mean_series))

    post_shock = mean_series[shock:end]

    # Steady state reference: average of pre-shock period
    pre_start = max(0, shock - 20)
    pre_ss = np.mean(mean_series[pre_start:shock])

    # Deviation from steady state
    if abs(pre_ss) > 1e-10:
        deviation = (post_shock - pre_ss) / abs(pre_ss) * 100.0
    else:
        deviation = post_shock - pre_ss

    t_axis = np.arange(len(deviation))

    # Pad if shorter than n_post
    if len(deviation) < n_post:
        pad = np.full(n_post - len(deviation), deviation[-1] if len(deviation) > 0 else 0)
        deviation = np.concatenate([deviation, pad])
        t_axis = np.arange(n_post)

    return t_axis, deviation


def _compute_abs_deviation(scenario_data: Dict, var: str,
                           cfg: CalibrationParams,
                           n_post: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute absolute deviation from pre-shock mean.
    Useful for interest rates and FX changes directly.
    """
    if var not in scenario_data:
        return np.arange(n_post), np.zeros(n_post)

    mean_series = scenario_data[var]['mean']
    shock = cfg.shock_period
    end = min(shock + n_post, len(mean_series))

    post_shock = mean_series[shock:end]
    pre_start = max(0, shock - 20)
    pre_ss = np.mean(mean_series[pre_start:shock])

    deviation = post_shock - pre_ss
    t_axis = np.arange(len(deviation))

    if len(deviation) < n_post:
        pad = np.full(n_post - len(deviation), deviation[-1] if len(deviation) > 0 else 0)
        deviation = np.concatenate([deviation, pad])
        t_axis = np.arange(n_post)

    return t_axis, deviation


def _compute_level_deviation(scenario_data: Dict, var: str,
                             cfg: CalibrationParams,
                             n_post: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return level (not percentage) deviation from pre-shock value.
    Good for quantities like bonds, cash, CBDC holdings.
    """
    if var not in scenario_data:
        return np.arange(n_post), np.zeros(n_post)

    mean_series = scenario_data[var]['mean']
    shock = cfg.shock_period
    end = min(shock + n_post, len(mean_series))

    post_shock = mean_series[shock:end]
    pre_start = max(0, shock - 20)
    pre_ss = np.mean(mean_series[pre_start:shock])

    deviation = post_shock - pre_ss
    t_axis = np.arange(len(deviation))

    if len(deviation) < n_post:
        pad = np.full(n_post - len(deviation), deviation[-1] if len(deviation) > 0 else 0)
        deviation = np.concatenate([deviation, pad])
        t_axis = np.arange(n_post)

    return t_axis, deviation


# ─────────────────────────────────────────────────────────
# Figure 1: 4×4 IRF Grid – Domestic Monetary Shock
# ─────────────────────────────────────────────────────────

def figure_1_irf_domestic_shock(results: Dict[str, Dict],
                                cfg: CalibrationParams,
                                save_path: str = 'fig1_irf_domestic_monetary_shock.png',
                                n_post: int = 20) -> str:
    """
    4×4 IRF grid for domestic expansionary monetary policy shock.

    Compares "Full model" (remunerated CBDC) vs "Model with only cash" (no CBDC).

    Layout:
        Row 1: Output (H),          CPI Inflation (H),  Risk-free Rate (H), Real FX
        Row 2: Output (F),          CPI Inflation (F),  Risk-free Rate (F), ΔFX
        Row 3: Cash (H),            Dom. Bonds (H),     For. Bonds (H),     CBDC (H)
        Row 4: Cash (F),            Dom. Bonds (F),     For. Bonds (F),     CBDC (F)
    """
    _set_publication_style()

    # Scenario mapping
    cbdc_scen = Scenario.DOMESTIC_MONETARY_SHOCK   # Full model (CBDC + shock)
    cash_scen = Scenario.NO_CBDC                    # Cash only (no CBDC baseline)

    cbdc_data = results.get(cbdc_scen, {})
    cash_data = results.get(cash_scen, {})

    if not cbdc_data or not cash_data:
        print(f"[Figures] WARNING: Missing data for Figure 1. "
              f"CBDC: {bool(cbdc_data)}, Cash: {bool(cash_data)}")
        return save_path

    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)

    # Panel specifications: (row, col, variable, title, dev_type)
    # dev_type: 'pct' = percentage deviation, 'abs' = absolute, 'level' = level change
    panels = [
        # Row 1: Home macro
        (0, 0, 'home_output',       'Output (H)',           'pct'),
        (0, 1, 'home_price_level',  'CPI Inflation (H)',    'pct'),
        (0, 2, 'home_policy_rate',  'Risk-free Rate (H)',   'abs'),
        (0, 3, 'exchange_rate',     'Real FX',              'pct'),
        # Row 2: Foreign macro
        (1, 0, 'foreign_output',    'Output (F)',           'pct'),
        (1, 1, 'foreign_price_level','CPI Inflation (F)',   'pct'),
        (1, 2, 'foreign_policy_rate','Risk-free Rate (F)',  'abs'),
        (1, 3, 'exchange_rate_change', r'$\Delta$FX',       'abs'),
        # Row 3: Home portfolio
        (2, 0, 'home_cash',         'Cash (H)',             'level'),
        (2, 1, 'home_bonds_domestic','Domestic Bonds (H)',  'level'),
        (2, 2, 'home_bonds_foreign','Foreign Bonds (H)',    'level'),
        (2, 3, 'home_cbdc',        'CBDC (H)',              'level'),
        # Row 4: Foreign portfolio
        (3, 0, 'foreign_deposits',  'Cash (F)',             'level'),
        (3, 1, 'foreign_bonds_foreign','Domestic Bonds (F)','level'),
        (3, 2, 'home_bonds_foreign','Foreign Bonds (F)',    'level'),
        (3, 3, 'foreign_cbdc',     'CBDC (F)',              'level'),
    ]

    for (row, col, var, title, dev_type) in panels:
        ax = axes[row, col]

        # Compute deviations
        if dev_type == 'pct':
            t_cbdc, dev_cbdc = _compute_ss_deviation(cbdc_data, {}, var, cfg, n_post)
            t_cash, dev_cash = _compute_ss_deviation(cash_data, {}, var, cfg, n_post)
        elif dev_type == 'abs':
            t_cbdc, dev_cbdc = _compute_abs_deviation(cbdc_data, var, cfg, n_post)
            t_cash, dev_cash = _compute_abs_deviation(cash_data, var, cfg, n_post)
        else:
            t_cbdc, dev_cbdc = _compute_level_deviation(cbdc_data, var, cfg, n_post)
            t_cash, dev_cash = _compute_level_deviation(cash_data, var, cfg, n_post)

        # Plot: Full model (solid black)
        ax.plot(t_cbdc + 1, dev_cbdc, color='black', linewidth=1.8,
                linestyle='-', label='Full model')

        # Plot: Cash-only model (dashed gray with circle markers)
        marker_every = max(1, n_post // 8)
        ax.plot(t_cash + 1, dev_cash, color='#666666', linewidth=1.3,
                linestyle='--', marker='o', markersize=4,
                markevery=marker_every, markerfacecolor='white',
                markeredgecolor='#666666', markeredgewidth=1.0,
                label='Model with only cash')

        # Zero line
        ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')

        # Confidence band for CBDC model
        if var in cbdc_data:
            shock = cfg.shock_period
            end = min(shock + n_post, len(cbdc_data[var]['p5']))
            if end > shock:
                p5 = cbdc_data[var]['p5'][shock:end]
                p95 = cbdc_data[var]['p95'][shock:end]
                pre_start = max(0, shock - 20)
                pre_ss = np.mean(cbdc_data[var]['mean'][pre_start:shock])
                if abs(pre_ss) > 1e-10 and dev_type == 'pct':
                    p5_dev = (p5 - pre_ss) / abs(pre_ss) * 100.0
                    p95_dev = (p95 - pre_ss) / abs(pre_ss) * 100.0
                else:
                    p5_dev = p5 - pre_ss
                    p95_dev = p95 - pre_ss
                t_band = np.arange(len(p5_dev)) + 1
                ax.fill_between(t_band, p5_dev, p95_dev,
                                alpha=0.12, color='black')

        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Periods', fontsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.tick_params(axis='both', which='major', labelsize=8)

        # Y-axis label only on left column
        if col == 0:
            if dev_type == 'pct':
                ax.set_ylabel('% dev. from SS', fontsize=8)
            elif dev_type == 'abs':
                ax.set_ylabel('Dev. from SS', fontsize=8)
            else:
                ax.set_ylabel('Level change', fontsize=8)

    # Legend on first panel
    axes[0, 0].legend(loc='upper right', fontsize=7,
                      framealpha=0.9, edgecolor='gray')

    fig.suptitle(
        'Figure 1: IRFs to Domestic Expansionary Monetary Policy Shock\n'
        f'(N={cfg.N_agents:,}, MC={cfg.n_monte_carlo}, T={cfg.T_periods})',
        fontsize=13, fontweight='bold', y=0.98
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[Figures] Saved {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────
# Figure 2: 4×4 IRF Grid – Foreign Interest Rate Shock
# ─────────────────────────────────────────────────────────

def figure_2_irf_foreign_shock(results: Dict[str, Dict],
                               cfg: CalibrationParams,
                               save_path: str = 'fig2_irf_foreign_interest_rate_shock.png',
                               n_post: int = 20) -> str:
    """
    4×4 IRF grid for foreign interest rate shock.
    Same layout as Figure 1, comparing CBDC vs cash-only.
    """
    _set_publication_style()

    cbdc_scen = Scenario.FOREIGN_INTEREST_RATE_SHOCK
    cash_scen = Scenario.NO_CBDC

    cbdc_data = results.get(cbdc_scen, {})
    cash_data = results.get(cash_scen, {})

    if not cbdc_data or not cash_data:
        print(f"[Figures] WARNING: Missing data for Figure 2.")
        return save_path

    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)

    panels = [
        (0, 0, 'home_output',       'Output (H)',           'pct'),
        (0, 1, 'home_price_level',  'CPI Inflation (H)',    'pct'),
        (0, 2, 'home_policy_rate',  'Risk-free Rate (H)',   'abs'),
        (0, 3, 'exchange_rate',     'Real FX',              'pct'),
        (1, 0, 'foreign_output',    'Output (F)',           'pct'),
        (1, 1, 'foreign_price_level','CPI Inflation (F)',   'pct'),
        (1, 2, 'foreign_policy_rate','Risk-free Rate (F)',  'abs'),
        (1, 3, 'exchange_rate_change', r'$\Delta$FX',       'abs'),
        (2, 0, 'home_cash',         'Cash (H)',             'level'),
        (2, 1, 'home_bonds_domestic','Domestic Bonds (H)',  'level'),
        (2, 2, 'home_bonds_foreign','Foreign Bonds (H)',    'level'),
        (2, 3, 'home_cbdc',        'CBDC (H)',              'level'),
        (3, 0, 'foreign_deposits',  'Cash (F)',             'level'),
        (3, 1, 'foreign_bonds_foreign','Domestic Bonds (F)','level'),
        (3, 2, 'home_bonds_foreign','Foreign Bonds (F)',    'level'),
        (3, 3, 'foreign_cbdc',     'CBDC (F)',              'level'),
    ]

    for (row, col, var, title, dev_type) in panels:
        ax = axes[row, col]

        if dev_type == 'pct':
            t_cbdc, dev_cbdc = _compute_ss_deviation(cbdc_data, {}, var, cfg, n_post)
            t_cash, dev_cash = _compute_ss_deviation(cash_data, {}, var, cfg, n_post)
        elif dev_type == 'abs':
            t_cbdc, dev_cbdc = _compute_abs_deviation(cbdc_data, var, cfg, n_post)
            t_cash, dev_cash = _compute_abs_deviation(cash_data, var, cfg, n_post)
        else:
            t_cbdc, dev_cbdc = _compute_level_deviation(cbdc_data, var, cfg, n_post)
            t_cash, dev_cash = _compute_level_deviation(cash_data, var, cfg, n_post)

        ax.plot(t_cbdc + 1, dev_cbdc, color='black', linewidth=1.8,
                linestyle='-', label='Full model')
        marker_every = max(1, n_post // 8)
        ax.plot(t_cash + 1, dev_cash, color='#666666', linewidth=1.3,
                linestyle='--', marker='o', markersize=4,
                markevery=marker_every, markerfacecolor='white',
                markeredgecolor='#666666', markeredgewidth=1.0,
                label='Model with only cash')
        ax.axhline(y=0, color='black', linewidth=0.5)

        if var in cbdc_data:
            shock = cfg.shock_period
            end = min(shock + n_post, len(cbdc_data[var]['p5']))
            if end > shock:
                p5 = cbdc_data[var]['p5'][shock:end]
                p95 = cbdc_data[var]['p95'][shock:end]
                pre_start = max(0, shock - 20)
                pre_ss = np.mean(cbdc_data[var]['mean'][pre_start:shock])
                if abs(pre_ss) > 1e-10 and dev_type == 'pct':
                    p5_dev = (p5 - pre_ss) / abs(pre_ss) * 100.0
                    p95_dev = (p95 - pre_ss) / abs(pre_ss) * 100.0
                else:
                    p5_dev = p5 - pre_ss
                    p95_dev = p95 - pre_ss
                t_band = np.arange(len(p5_dev)) + 1
                ax.fill_between(t_band, p5_dev, p95_dev,
                                alpha=0.12, color='black')

        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Periods', fontsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.tick_params(axis='both', which='major', labelsize=8)
        if col == 0:
            if dev_type == 'pct':
                ax.set_ylabel('% dev. from SS', fontsize=8)
            elif dev_type == 'abs':
                ax.set_ylabel('Dev. from SS', fontsize=8)
            else:
                ax.set_ylabel('Level change', fontsize=8)

    axes[0, 0].legend(loc='upper right', fontsize=7,
                      framealpha=0.9, edgecolor='gray')

    fig.suptitle(
        'Figure 2: IRFs to Foreign Interest Rate Shock\n'
        f'(N={cfg.N_agents:,}, MC={cfg.n_monte_carlo}, T={cfg.T_periods})',
        fontsize=13, fontweight='bold', y=0.98
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[Figures] Saved {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────
# Figure 3: Trade Flow Comparison Across CBDC Designs
# ─────────────────────────────────────────────────────────

def figure_3_trade_flows(results: Dict[str, Dict],
                         cfg: CalibrationParams,
                         save_path: str = 'fig3_trade_flows.png') -> str:
    """
    2×2 panel comparing trade flows across CBDC design scenarios.

    Panels:
        (a) Exports (H) – all scenarios
        (b) Imports (H) – all scenarios
        (c) Trade Balance (H) – all scenarios
        (d) Exchange Rate – all scenarios
    """
    _set_publication_style()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.35, wspace=0.30)

    # Scenario styling
    scen_styles = {
        Scenario.NO_CBDC: {
            'color': '#2c3e50', 'ls': '--', 'lw': 1.8,
            'marker': 'o', 'ms': 3, 'label': 'No CBDC (Cash Only)'
        },
        Scenario.NON_REMUNERATED_CBDC: {
            'color': '#e74c3c', 'ls': '-', 'lw': 1.5,
            'marker': None, 'ms': 0, 'label': 'Non-remun. CBDC'
        },
        Scenario.REMUNERATED_CBDC: {
            'color': '#3498db', 'ls': '-', 'lw': 1.8,
            'marker': None, 'ms': 0, 'label': 'Remunerated CBDC'
        },
        Scenario.CBDC_FOREIGN_ACCESS: {
            'color': '#2ecc71', 'ls': '-', 'lw': 1.5,
            'marker': 's', 'ms': 3, 'label': 'CBDC + Foreign Access'
        },
        Scenario.CBDC_FOREIGN_RESTRICTED: {
            'color': '#9b59b6', 'ls': '-.', 'lw': 1.5,
            'marker': None, 'ms': 0, 'label': 'CBDC + Restricted'
        },
    }

    panels = [
        (0, 0, 'home_exports',       'Exports (Home)',      'Level'),
        (0, 1, 'home_imports',       'Imports (Home)',      'Level'),
        (1, 0, 'home_trade_balance', 'Trade Balance (Home)', 'Level'),
        (1, 1, 'exchange_rate',      'Exchange Rate',       'Level'),
    ]

    T = cfg.T_periods
    t_axis = np.arange(T)

    for (row, col, var, title, ylabel) in panels:
        ax = axes[row, col]

        for scen, style in scen_styles.items():
            if scen not in results or var not in results[scen]:
                continue
            mean = results[scen][var]['mean'][:T]
            ax.plot(t_axis, mean, color=style['color'],
                    linewidth=style['lw'], linestyle=style['ls'],
                    marker=style['marker'], markersize=style['ms'],
                    markevery=max(1, T // 10),
                    markerfacecolor='white',
                    markeredgecolor=style['color'],
                    label=style['label'])

            # Confidence band
            p5 = results[scen][var]['p5'][:T]
            p95 = results[scen][var]['p95'][:T]
            ax.fill_between(t_axis, p5, p95, alpha=0.06,
                            color=style['color'])

        ax.axvline(x=cfg.shock_period, color='gray', linestyle=':',
                   alpha=0.5, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Period', fontsize=9)
        ax.grid(True, alpha=0.25, linewidth=0.4)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9,
                      edgecolor='gray', ncol=1)

    fig.suptitle(
        'Figure 3: Trade Flows Across CBDC Design Scenarios\n'
        f'(N={cfg.N_agents:,}, MC={cfg.n_monte_carlo})',
        fontsize=13, fontweight='bold', y=0.98
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[Figures] Saved {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────
# Figure 4: Portfolio Composition & Dollarization Dynamics
# ─────────────────────────────────────────────────────────

def figure_4_portfolio_dollarization(results: Dict[str, Dict],
                                    cfg: CalibrationParams,
                                    save_path: str = 'fig4_portfolio_dollarization.png') -> str:
    """
    3×2 panel showing portfolio allocation and dollarization.

    Panels:
        (a) Dollarization Index ω_t – Home
        (b) Deposit Share – Home
        (c) CBDC Share – Home
        (d) Foreign Bond Share – Home
        (e) Cash Share – Home
        (f) Monetary Autonomy Index
    """
    _set_publication_style()

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    fig.subplots_adjust(hspace=0.40, wspace=0.30)

    scen_styles = {
        Scenario.NO_CBDC: {
            'color': '#2c3e50', 'ls': '--', 'lw': 1.8,
            'marker': 'o', 'ms': 3, 'label': 'No CBDC'
        },
        Scenario.NON_REMUNERATED_CBDC: {
            'color': '#e74c3c', 'ls': '-', 'lw': 1.4,
            'marker': None, 'ms': 0, 'label': 'Non-remun.'
        },
        Scenario.REMUNERATED_CBDC: {
            'color': '#3498db', 'ls': '-', 'lw': 1.8,
            'marker': None, 'ms': 0, 'label': 'Remunerated'
        },
        Scenario.CBDC_FOREIGN_ACCESS: {
            'color': '#2ecc71', 'ls': '-', 'lw': 1.4,
            'marker': 's', 'ms': 3, 'label': 'Foreign Access'
        },
        Scenario.CBDC_FOREIGN_RESTRICTED: {
            'color': '#9b59b6', 'ls': '-.', 'lw': 1.4,
            'marker': None, 'ms': 0, 'label': 'Restricted'
        },
    }

    panels = [
        (0, 0, 'home_dollarization',  r'(a) Dollarization Index $\omega_t$', r'$\omega_t$'),
        (0, 1, 'home_deposit_share',  '(b) Deposit Share (Home)',    'Share'),
        (1, 0, 'home_cbdc_share',     '(c) CBDC Share (Home)',       'Share'),
        (1, 1, 'home_foreign_share',  '(d) Foreign Bond Share (Home)', 'Share'),
        (2, 0, 'home_cash_share',     '(e) Cash Share (Home)',       'Share'),
        (2, 1, 'monetary_autonomy',   r'(f) Monetary Autonomy $|i_{dom}-i^*|$', 'Index'),
    ]

    T = cfg.T_periods
    t_axis = np.arange(T)

    for (row, col, var, title, ylabel) in panels:
        ax = axes[row, col]

        for scen, style in scen_styles.items():
            if scen not in results or var not in results[scen]:
                continue
            mean = results[scen][var]['mean'][:T]
            ax.plot(t_axis, mean, color=style['color'],
                    linewidth=style['lw'], linestyle=style['ls'],
                    marker=style['marker'], markersize=style['ms'],
                    markevery=max(1, T // 10),
                    markerfacecolor='white',
                    markeredgecolor=style['color'],
                    label=style['label'])

        ax.axvline(x=cfg.shock_period, color='gray', linestyle=':',
                   alpha=0.5, linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Period', fontsize=9)
        ax.grid(True, alpha=0.25, linewidth=0.4)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9,
                      edgecolor='gray', ncol=1)

    fig.suptitle(
        'Figure 4: Portfolio Composition & Dollarization Across CBDC Designs\n'
        f'(N={cfg.N_agents:,}, MC={cfg.n_monte_carlo})',
        fontsize=13, fontweight='bold', y=0.98
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[Figures] Saved {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────
# Figure 5: Welfare Comparison Bar Chart
# ─────────────────────────────────────────────────────────

def figure_5_welfare(welfare_results: Dict[str, Dict],
                     cfg: CalibrationParams,
                     save_path: str = 'fig5_welfare_comparison.png') -> str:
    """
    Grouped bar chart comparing welfare (Home and Foreign)
    across all CBDC design scenarios, with error bars from
    Monte Carlo standard deviation.
    """
    _set_publication_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.subplots_adjust(wspace=0.30)

    baseline_h = welfare_results.get(Scenario.NO_CBDC, {}).get('home', 0)
    baseline_f = welfare_results.get(Scenario.NO_CBDC, {}).get('foreign', 0)

    scenarios = []
    labels = []
    dw_home = []
    dw_foreign = []
    dw_home_err = []
    dw_foreign_err = []

    scenario_labels = {
        Scenario.NO_CBDC: 'No CBDC',
        Scenario.NON_REMUNERATED_CBDC: 'Non-remun.\nCBDC',
        Scenario.REMUNERATED_CBDC: 'Remunerated\nCBDC',
        Scenario.CBDC_FOREIGN_ACCESS: 'Foreign\nAccess',
        Scenario.CBDC_FOREIGN_RESTRICTED: 'Restricted\nAccess',
        Scenario.DOMESTIC_MONETARY_SHOCK: 'Domestic\nShock',
        Scenario.FOREIGN_INTEREST_RATE_SHOCK: 'Foreign\nShock',
    }

    colors_bar = ['#2c3e50', '#e74c3c', '#3498db', '#2ecc71',
                  '#9b59b6', '#f39c12', '#1abc9c']

    for i, scen in enumerate(Scenario.ALL):
        if scen not in welfare_results:
            continue
        w = welfare_results[scen]
        change_h = ((w['home'] - baseline_h) / max(abs(baseline_h), 1e-10)) * 100
        change_f = ((w['foreign'] - baseline_f) / max(abs(baseline_f), 1e-10)) * 100
        err_h = (w.get('home_std', 0) / max(abs(baseline_h), 1e-10)) * 100
        err_f = (w.get('foreign_std', 0) / max(abs(baseline_f), 1e-10)) * 100

        scenarios.append(scen)
        labels.append(scenario_labels.get(scen, scen[:10]))
        dw_home.append(change_h)
        dw_foreign.append(change_f)
        dw_home_err.append(err_h)
        dw_foreign_err.append(err_f)

    x = np.arange(len(scenarios))

    # Panel (a): Home welfare change
    ax = axes[0]
    bars = ax.bar(x, dw_home, width=0.6, color=colors_bar[:len(scenarios)],
                  edgecolor='black', linewidth=0.5, alpha=0.85,
                  yerr=dw_home_err, capsize=3, error_kw={'linewidth': 0.8})
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=0)
    ax.set_ylabel(r'$\Delta W$ (%)', fontsize=10)
    ax.set_title('(a) Home Country Welfare Change', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.25, axis='y', linewidth=0.4)

    # Panel (b): Foreign welfare change
    ax = axes[1]
    bars = ax.bar(x, dw_foreign, width=0.6, color=colors_bar[:len(scenarios)],
                  edgecolor='black', linewidth=0.5, alpha=0.85,
                  yerr=dw_foreign_err, capsize=3, error_kw={'linewidth': 0.8})
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=0)
    ax.set_ylabel(r'$\Delta W$ (%)', fontsize=10)
    ax.set_title('(b) Foreign Country Welfare Change', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.25, axis='y', linewidth=0.4)

    fig.suptitle(
        'Figure 5: Welfare Comparison Across CBDC Design Scenarios\n'
        f'(MC={cfg.n_monte_carlo} runs, relative to No-CBDC baseline)',
        fontsize=13, fontweight='bold', y=1.02
    )

    plt.savefig(save_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[Figures] Saved {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────
# Master function: Generate all figures
# ─────────────────────────────────────────────────────────

def generate_all_figures(results: Dict[str, Dict],
                         welfare_results: Dict[str, Dict],
                         cfg: CalibrationParams,
                         output_dir: str = '.') -> List[str]:
    """
    Generate all five publication-quality figures.

    Returns list of saved file paths.
    """
    import os
    paths = []

    paths.append(figure_1_irf_domestic_shock(
        results, cfg,
        save_path=os.path.join(output_dir, 'fig1_irf_domestic_monetary_shock.png')
    ))

    paths.append(figure_2_irf_foreign_shock(
        results, cfg,
        save_path=os.path.join(output_dir, 'fig2_irf_foreign_interest_rate_shock.png')
    ))

    paths.append(figure_3_trade_flows(
        results, cfg,
        save_path=os.path.join(output_dir, 'fig3_trade_flows.png')
    ))

    paths.append(figure_4_portfolio_dollarization(
        results, cfg,
        save_path=os.path.join(output_dir, 'fig4_portfolio_dollarization.png')
    ))

    paths.append(figure_5_welfare(
        welfare_results, cfg,
        save_path=os.path.join(output_dir, 'fig5_welfare_comparison.png')
    ))

    print(f"\n[Figures] All {len(paths)} figures saved to {output_dir}/")
    return paths
