"""
CSV-Based Figure Generator
============================

Reads the four exported CSV files and generates all publication-quality
figures. This decouples figure generation from the simulation engine,
allowing post-hoc re-plotting without re-running the model.

Figures produced:
    fig1  – 4×4 IRF grid: domestic monetary shock (CBDC vs cash-only)
    fig2  – 4×4 IRF grid: foreign interest rate shock (CBDC vs cash-only)
    fig3  – 2×2 trade flow comparison across CBDC designs
    fig4  – 3×2 portfolio composition & dollarization dynamics
    fig5  – Welfare bar chart (Home & Foreign) across scenarios
    fig6  – 4×2 all-scenario IRF overlay (8 key variables)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Tuple


# ─────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────

def _set_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 0.8,
        'lines.linewidth': 1.5,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'text.usetex': False,
    })


# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────

def _load(output_dir: str) -> dict:
    """Load the four CSVs into a dict of DataFrames."""
    files = {
        'macro': 'macro_variables.csv',
        'portfolio': 'portfolio_shares.csv',
        'trade': 'trade_flows.csv',
        'welfare': 'welfare_metrics.csv',
    }
    data = {}
    for key, fname in files.items():
        path = os.path.join(output_dir, fname)
        if os.path.exists(path):
            data[key] = pd.read_csv(path)
        else:
            print(f"[csv_figures] WARNING: {path} not found")
            data[key] = pd.DataFrame()
    return data


def _get_series(df: pd.DataFrame, scenario: str, var: str,
                stat: str = 'mean') -> np.ndarray:
    """Extract a time series for (scenario, variable_stat)."""
    col = f'{var}_{stat}'
    sub = df[df['scenario'] == scenario]
    if col in sub.columns:
        return sub[col].values
    return np.array([])


def _ss_deviation(series: np.ndarray, shock: int,
                  n_post: int = 20, pct: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute deviation from pre-shock mean, post-shock window."""
    if len(series) == 0:
        return np.arange(n_post), np.zeros(n_post)
    pre_start = max(0, shock - 20)
    pre_ss = np.mean(series[pre_start:shock]) if shock > 0 else series[0]
    end = min(shock + n_post, len(series))
    post = series[shock:end]
    if pct and abs(pre_ss) > 1e-10:
        dev = (post - pre_ss) / abs(pre_ss) * 100.0
    else:
        dev = post - pre_ss
    t = np.arange(len(dev))
    if len(dev) < n_post:
        pad = np.full(n_post - len(dev), dev[-1] if len(dev) > 0 else 0)
        dev = np.concatenate([dev, pad])
        t = np.arange(n_post)
    return t, dev


# ─────────────────────────────────────────────────────────
# Figure 1 – IRF Domestic Monetary Shock (4×4)
# ─────────────────────────────────────────────────────────

def _fig1(data: dict, output_dir: str, shock: int = 100, n_post: int = 20) -> str:
    _set_style()

    macro = data['macro']
    port  = data['portfolio']

    cbdc_scen = 'domestic_monetary_shock'
    cash_scen = 'no_cbdc'

    panels = [
        # (csv_key, var_root,               title,                dev_pct)
        ('macro', 'home_output',             'Output (H)',           True),
        ('macro', 'home_price_level',        'CPI Inflation (H)',    True),
        ('macro', 'home_policy_rate',        'Risk-free Rate (H)',   False),
        ('macro', 'exchange_rate',           'Real FX',              True),
        ('macro', 'foreign_output',          'Output (F)',           True),
        ('macro', 'foreign_price_level',     'CPI Inflation (F)',    True),
        ('macro', 'foreign_policy_rate',     'Risk-free Rate (F)',   False),
        ('macro', 'exchange_rate_change',    r'$\Delta$FX',          False),
        ('portfolio', 'home_cash',           'Cash (H)',             False),
        ('portfolio', 'home_bonds_domestic', 'Domestic Bonds (H)',   False),
        ('portfolio', 'home_bonds_foreign',  'Foreign Bonds (H)',    False),
        ('portfolio', 'home_cbdc',           'CBDC (H)',             False),
        ('portfolio', 'foreign_deposits',    'Cash (F)',             False),
        ('portfolio', 'foreign_bonds_foreign','Domestic Bonds (F)',  False),
        ('portfolio', 'home_bonds_foreign',  'Foreign Bonds (F)',    False),
        ('portfolio', 'foreign_cbdc',        'CBDC (F)',             False),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)

    for idx, (csv_key, var, title, pct) in enumerate(panels):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        df = data[csv_key]

        series_cbdc = _get_series(df, cbdc_scen, var)
        series_cash = _get_series(df, cash_scen, var)

        t_c, dev_c = _ss_deviation(series_cbdc, shock, n_post, pct)
        t_b, dev_b = _ss_deviation(series_cash, shock, n_post, pct)

        ax.plot(t_c + 1, dev_c, 'k-', lw=1.8, label='Full model')
        me = max(1, n_post // 8)
        ax.plot(t_b + 1, dev_b, color='#666666', ls='--', lw=1.3,
                marker='o', ms=4, markevery=me, mfc='white',
                mec='#666666', mew=1.0, label='Model with only cash')

        # Confidence band (CBDC)
        p5  = _get_series(df, cbdc_scen, var, 'p5')
        p95 = _get_series(df, cbdc_scen, var, 'p95')
        if len(p5) > 0:
            _, d5  = _ss_deviation(p5,  shock, n_post, pct)
            _, d95 = _ss_deviation(p95, shock, n_post, pct)
            ax.fill_between(t_c + 1, d5, d95, alpha=0.12, color='black')

        ax.axhline(0, color='black', lw=0.5)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Periods', fontsize=8)
        ax.grid(True, alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=8)
        if col == 0:
            ax.set_ylabel('% dev.' if pct else 'Dev.', fontsize=8)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9)
    fig.suptitle('Figure 1: IRFs to Domestic Expansionary Monetary Policy Shock',
                 fontsize=13, fontweight='bold', y=0.98)

    path = os.path.join(output_dir, 'fig1_irf_domestic_monetary_shock.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Figure 2 – IRF Foreign Interest Rate Shock (4×4)
# ─────────────────────────────────────────────────────────

def _fig2(data: dict, output_dir: str, shock: int = 100, n_post: int = 20) -> str:
    _set_style()

    cbdc_scen = 'foreign_interest_rate_shock'
    cash_scen = 'no_cbdc'

    panels = [
        ('macro', 'home_output',             'Output (H)',           True),
        ('macro', 'home_price_level',        'CPI Inflation (H)',    True),
        ('macro', 'home_policy_rate',        'Risk-free Rate (H)',   False),
        ('macro', 'exchange_rate',           'Real FX',              True),
        ('macro', 'foreign_output',          'Output (F)',           True),
        ('macro', 'foreign_price_level',     'CPI Inflation (F)',    True),
        ('macro', 'foreign_policy_rate',     'Risk-free Rate (F)',   False),
        ('macro', 'exchange_rate_change',    r'$\Delta$FX',          False),
        ('portfolio', 'home_cash',           'Cash (H)',             False),
        ('portfolio', 'home_bonds_domestic', 'Domestic Bonds (H)',   False),
        ('portfolio', 'home_bonds_foreign',  'Foreign Bonds (H)',    False),
        ('portfolio', 'home_cbdc',           'CBDC (H)',             False),
        ('portfolio', 'foreign_deposits',    'Cash (F)',             False),
        ('portfolio', 'foreign_bonds_foreign','Domestic Bonds (F)',  False),
        ('portfolio', 'home_bonds_foreign',  'Foreign Bonds (F)',    False),
        ('portfolio', 'foreign_cbdc',        'CBDC (F)',             False),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)

    for idx, (csv_key, var, title, pct) in enumerate(panels):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        df = data[csv_key]

        series_cbdc = _get_series(df, cbdc_scen, var)
        series_cash = _get_series(df, cash_scen, var)

        t_c, dev_c = _ss_deviation(series_cbdc, shock, n_post, pct)
        t_b, dev_b = _ss_deviation(series_cash, shock, n_post, pct)

        ax.plot(t_c + 1, dev_c, 'k-', lw=1.8, label='Full model')
        me = max(1, n_post // 8)
        ax.plot(t_b + 1, dev_b, color='#666666', ls='--', lw=1.3,
                marker='o', ms=4, markevery=me, mfc='white',
                mec='#666666', mew=1.0, label='Model with only cash')

        p5  = _get_series(df, cbdc_scen, var, 'p5')
        p95 = _get_series(df, cbdc_scen, var, 'p95')
        if len(p5) > 0:
            _, d5  = _ss_deviation(p5,  shock, n_post, pct)
            _, d95 = _ss_deviation(p95, shock, n_post, pct)
            ax.fill_between(t_c + 1, d5, d95, alpha=0.12, color='black')

        ax.axhline(0, color='black', lw=0.5)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Periods', fontsize=8)
        ax.grid(True, alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=8)
        if col == 0:
            ax.set_ylabel('% dev.' if pct else 'Dev.', fontsize=8)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9)
    fig.suptitle('Figure 2: IRFs to Foreign Interest Rate Shock',
                 fontsize=13, fontweight='bold', y=0.98)

    path = os.path.join(output_dir, 'fig2_irf_foreign_interest_rate_shock.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Figure 3 – Trade Flows (2×2)
# ─────────────────────────────────────────────────────────

def _fig3(data: dict, output_dir: str, shock: int = 100) -> str:
    _set_style()
    trade = data['trade']

    scen_styles = [
        ('no_cbdc',               '#2c3e50', '--', 'o', 'No CBDC (Cash Only)'),
        ('non_remunerated_cbdc',  '#e74c3c', '-',  None, 'Non-remun. CBDC'),
        ('remunerated_cbdc',      '#3498db', '-',  None, 'Remunerated CBDC'),
        ('cbdc_foreign_access',   '#2ecc71', '-',  's',  'CBDC + Foreign Access'),
        ('cbdc_foreign_restricted','#9b59b6','-.', None, 'CBDC + Restricted'),
    ]

    panels = [
        ('home_exports',       'Exports (Home)',       'Level'),
        ('home_imports',       'Imports (Home)',       'Level'),
        ('home_trade_balance', 'Trade Balance (Home)', 'Level'),
        ('exchange_rate',      'Exchange Rate',        'Level'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.subplots_adjust(hspace=0.35, wspace=0.30)

    for idx, (var, title, ylabel) in enumerate(panels):
        row, col = divmod(idx, 2)
        ax = axes[row, col]

        for scen, color, ls, marker, label in scen_styles:
            series = _get_series(trade, scen, var)
            if len(series) == 0:
                continue
            t = np.arange(len(series))
            me = max(1, len(series) // 10) if marker else 0
            ax.plot(t, series, color=color, ls=ls, lw=1.5,
                    marker=marker, ms=3, markevery=me if me > 0 else None,
                    mfc='white', mec=color, label=label)

            p5  = _get_series(trade, scen, var, 'p5')
            p95 = _get_series(trade, scen, var, 'p95')
            if len(p5) > 0:
                ax.fill_between(t, p5, p95, alpha=0.06, color=color)

        ax.axvline(shock, color='gray', ls=':', alpha=0.5, lw=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Period', fontsize=9)
        ax.grid(True, alpha=0.25, lw=0.4)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9, ncol=1)
    fig.suptitle('Figure 3: Trade Flows Across CBDC Design Scenarios',
                 fontsize=13, fontweight='bold', y=0.98)

    path = os.path.join(output_dir, 'fig3_trade_flows.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Figure 4 – Portfolio & Dollarization (3×2)
# ─────────────────────────────────────────────────────────

def _fig4(data: dict, output_dir: str, shock: int = 100) -> str:
    _set_style()
    port = data['portfolio']
    macro = data['macro']

    scen_styles = [
        ('no_cbdc',               '#2c3e50', '--', 'o', 'No CBDC'),
        ('non_remunerated_cbdc',  '#e74c3c', '-',  None, 'Non-remun.'),
        ('remunerated_cbdc',      '#3498db', '-',  None, 'Remunerated'),
        ('cbdc_foreign_access',   '#2ecc71', '-',  's',  'Foreign Access'),
        ('cbdc_foreign_restricted','#9b59b6','-.', None, 'Restricted'),
    ]

    panels = [
        ('portfolio', 'home_dollarization',  r'(a) Dollarization $\omega_t$',     r'$\omega_t$'),
        ('portfolio', 'home_deposit_share',  '(b) Deposit Share (Home)',           'Share'),
        ('portfolio', 'home_cbdc_share',     '(c) CBDC Share (Home)',              'Share'),
        ('portfolio', 'home_foreign_share',  '(d) Foreign Bond Share (Home)',      'Share'),
        ('portfolio', 'home_cash_share',     '(e) Cash Share (Home)',              'Share'),
        ('macro',     'monetary_autonomy',   r'(f) Monetary Autonomy $|i-i^*|$',  'Index'),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    fig.subplots_adjust(hspace=0.40, wspace=0.30)

    for idx, (csv_key, var, title, ylabel) in enumerate(panels):
        row, col = divmod(idx, 2)
        ax = axes[row, col]
        df = data[csv_key]

        for scen, color, ls, marker, label in scen_styles:
            series = _get_series(df, scen, var)
            if len(series) == 0:
                continue
            t = np.arange(len(series))
            me = max(1, len(series) // 10) if marker else 0
            ax.plot(t, series, color=color, ls=ls, lw=1.5,
                    marker=marker, ms=3, markevery=me if me > 0 else None,
                    mfc='white', mec=color, label=label)

        ax.axvline(shock, color='gray', ls=':', alpha=0.5, lw=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel('Period', fontsize=9)
        ax.grid(True, alpha=0.25, lw=0.4)

    axes[0, 0].legend(fontsize=7, loc='best', framealpha=0.9)
    fig.suptitle('Figure 4: Portfolio Composition & Dollarization Dynamics',
                 fontsize=13, fontweight='bold', y=0.98)

    path = os.path.join(output_dir, 'fig4_portfolio_dollarization.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Figure 5 – Welfare Bar Chart
# ─────────────────────────────────────────────────────────

def _fig5(data: dict, output_dir: str) -> str:
    _set_style()
    wdf = data['welfare']
    if wdf.empty:
        return ''

    labels_map = {
        'no_cbdc': 'No CBDC',
        'non_remunerated_cbdc': 'Non-remun.\nCBDC',
        'remunerated_cbdc': 'Remunerated\nCBDC',
        'cbdc_foreign_access': 'Foreign\nAccess',
        'cbdc_foreign_restricted': 'Restricted\nAccess',
        'domestic_monetary_shock': 'Domestic\nShock',
        'foreign_interest_rate_shock': 'Foreign\nShock',
    }
    colors_bar = ['#2c3e50', '#e74c3c', '#3498db', '#2ecc71',
                  '#9b59b6', '#f39c12', '#1abc9c']

    labels = [labels_map.get(s, s[:12]) for s in wdf['scenario']]
    dw_h = wdf['home_welfare_change_pct'].values
    dw_f = wdf['foreign_welfare_change_pct'].values

    # Compute MC error bars from welfare_std columns
    baseline_h = wdf.loc[wdf['scenario'] == 'no_cbdc', 'home_welfare'].values
    baseline_h = baseline_h[0] if len(baseline_h) > 0 else 1.0
    baseline_f = wdf.loc[wdf['scenario'] == 'no_cbdc', 'foreign_welfare'].values
    baseline_f = baseline_f[0] if len(baseline_f) > 0 else 1.0

    err_h = wdf['home_welfare_std'].values / max(abs(baseline_h), 1e-10) * 100
    err_f = wdf['foreign_welfare_std'].values / max(abs(baseline_f), 1e-10) * 100

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.subplots_adjust(wspace=0.30)

    for ax_idx, (vals, errs, title) in enumerate([
        (dw_h, err_h, '(a) Home Country Welfare Change'),
        (dw_f, err_f, '(b) Foreign Country Welfare Change'),
    ]):
        ax = axes[ax_idx]
        ax.bar(x, vals, width=0.6, color=colors_bar[:len(x)],
               edgecolor='black', lw=0.5, alpha=0.85,
               yerr=errs, capsize=3, error_kw={'linewidth': 0.8})
        ax.axhline(0, color='black', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(r'$\Delta W$ (%)', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.25, axis='y', lw=0.4)

    fig.suptitle('Figure 5: Welfare Comparison Across CBDC Design Scenarios',
                 fontsize=13, fontweight='bold', y=1.02)
    path = os.path.join(output_dir, 'fig5_welfare_comparison.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Figure 6 – All-Scenario IRF Overlay (4×2)
# ─────────────────────────────────────────────────────────

def _fig6(data: dict, output_dir: str, shock: int = 100) -> str:
    _set_style()
    macro = data['macro']

    all_scen_styles = [
        ('no_cbdc',               '#2c3e50', '--', 'No CBDC'),
        ('non_remunerated_cbdc',  '#e74c3c', '-',  'Non-remun. CBDC'),
        ('remunerated_cbdc',      '#3498db', '-',  'Remun. CBDC'),
        ('cbdc_foreign_access',   '#2ecc71', '-',  'Foreign Access'),
        ('cbdc_foreign_restricted','#9b59b6','-.', 'Restricted'),
        ('domestic_monetary_shock','#f39c12','-',  'Dom. Shock'),
        ('foreign_interest_rate_shock','#1abc9c','-','For. Shock'),
    ]

    panels = [
        ('home_output',               'Home Output'),
        ('foreign_output',            'Foreign Output'),
        ('home_price_level',          'Home CPI'),
        ('exchange_rate',             'Exchange Rate'),
        ('home_policy_rate',          'Home Policy Rate'),
        ('interest_rate_differential','Interest Rate Diff.'),
        ('monetary_autonomy',         'Monetary Autonomy'),
        ('i_dom_effective',           'Effective Dom. Rate'),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    fig.subplots_adjust(hspace=0.40, wspace=0.30)

    for idx, (var, title) in enumerate(panels):
        row, col = divmod(idx, 2)
        ax = axes[row, col]

        for scen, color, ls, label in all_scen_styles:
            series = _get_series(macro, scen, var)
            if len(series) == 0:
                continue
            t = np.arange(len(series))
            ax.plot(t, series, color=color, ls=ls, lw=1.3, label=label)

        ax.axvline(shock, color='gray', ls=':', alpha=0.5, lw=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Period', fontsize=9)
        ax.grid(True, alpha=0.25, lw=0.4)

    axes[0, 0].legend(fontsize=6, loc='best', framealpha=0.9, ncol=2)
    fig.suptitle('Figure 6: All-Scenario Macro Variable Comparison',
                 fontsize=13, fontweight='bold', y=0.99)

    path = os.path.join(output_dir, 'fig6_all_scenario_overlay.png')
    plt.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"[csv_figures] Saved {path}")
    return path


# ─────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────

def generate_figures_from_csv(output_dir: str, shock_period: int = 100) -> List[str]:
    """
    Read CSV files from output_dir and generate all 6 figures.

    Parameters
    ----------
    output_dir : str
        Directory containing the 4 CSV files.
    shock_period : int
        Period at which the shock was applied.

    Returns
    -------
    list of str
        Paths of saved figure files.
    """
    data = _load(output_dir)
    paths = []

    paths.append(_fig1(data, output_dir, shock=shock_period))
    paths.append(_fig2(data, output_dir, shock=shock_period))
    paths.append(_fig3(data, output_dir, shock=shock_period))
    paths.append(_fig4(data, output_dir, shock=shock_period))
    paths.append(_fig5(data, output_dir))
    paths.append(_fig6(data, output_dir, shock=shock_period))

    paths = [p for p in paths if p]
    print(f"\n[csv_figures] {len(paths)} figures generated from CSV in {output_dir}")
    return paths
