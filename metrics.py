"""
Metrics and Output Analysis
============================

Computes:
    1. IRF-style deviations from steady state
    2. Welfare measures (discounted utility)
    3. Monetary autonomy index
    4. UIP deviations
    5. Convergence diagnostics
    6. Monte Carlo confidence bands
    7. Publication-quality plots

All metrics follow the identification strategy outlined
in the research design.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from typing import Dict, List, Optional
from config import CalibrationParams, Scenario


class Metrics:
    """
    Computes and stores all model metrics.
    """

    def __init__(self, cfg: CalibrationParams):
        self.cfg = cfg

    # ────────────────────────────────────────────────────
    # IRF Computation
    # ────────────────────────────────────────────────────

    @staticmethod
    def compute_irf(scenario_data: pd.DataFrame,
                    baseline_data: pd.DataFrame,
                    variables: List[str]) -> pd.DataFrame:
        """
        Compute impulse response functions as percentage
        deviations from baseline (no-CBDC) steady state.

        IRF_t = (X_t^scenario - X_t^baseline) / |X_t^baseline| * 100
        """
        irf = pd.DataFrame(index=scenario_data.index)
        irf['period'] = scenario_data['period'].values

        for var in variables:
            if var in scenario_data.columns and var in baseline_data.columns:
                baseline_vals = baseline_data[var].values
                scenario_vals = scenario_data[var].values

                # Handle length mismatch
                min_len = min(len(baseline_vals), len(scenario_vals))
                b = baseline_vals[:min_len]
                s = scenario_vals[:min_len]

                denom = np.where(np.abs(b) > 1e-10, np.abs(b), 1.0)
                dev = (s - b) / denom * 100.0

                irf_col = np.full(len(scenario_data), np.nan)
                irf_col[:min_len] = dev
                irf[var] = irf_col

        return irf

    # ────────────────────────────────────────────────────
    # Welfare
    # ────────────────────────────────────────────────────

    @staticmethod
    def compute_welfare(utility_series: np.ndarray, beta: float) -> float:
        """
        Discounted lifetime welfare:
            W = Σ_t β^t U_t
        """
        T = len(utility_series)
        discount = beta ** np.arange(T)
        return float(np.sum(discount * utility_series))

    @staticmethod
    def welfare_change(welfare_scenario: float, welfare_baseline: float) -> float:
        """Percentage welfare change."""
        if abs(welfare_baseline) < 1e-10:
            return 0.0
        return (welfare_scenario - welfare_baseline) / abs(welfare_baseline) * 100.0

    # ────────────────────────────────────────────────────
    # Monetary Autonomy
    # ────────────────────────────────────────────────────

    @staticmethod
    def monetary_autonomy_index(i_dom: np.ndarray, i_star: np.ndarray) -> np.ndarray:
        """
        Autonomy_t = |i_t^dom - i_t^*|
        """
        return np.abs(i_dom - i_star)

    # ────────────────────────────────────────────────────
    # UIP Deviation
    # ────────────────────────────────────────────────────

    @staticmethod
    def uip_deviation(i_dom: np.ndarray, i_star: np.ndarray,
                      expected_dep: np.ndarray, risk_premium: float) -> np.ndarray:
        """
        UIP deviation:
            dev_t = i_t^dom - i_t^* - E_t(ΔE/E) - ρ
        """
        return i_dom - i_star - expected_dep - risk_premium

    # ────────────────────────────────────────────────────
    # Monte Carlo Aggregation
    # ────────────────────────────────────────────────────

    @staticmethod
    def aggregate_monte_carlo(mc_results: List[pd.DataFrame],
                              variables: List[str]) -> Dict:
        """
        Compute mean, 5th/95th percentile across Monte Carlo runs.

        Returns dict of {var: {'mean': array, 'p5': array, 'p95': array}}
        """
        aggregated = {}
        n_runs = len(mc_results)
        if n_runs == 0:
            return aggregated

        T = len(mc_results[0])

        for var in variables:
            matrix = np.zeros((n_runs, T))
            for i, df in enumerate(mc_results):
                if var in df.columns:
                    vals = df[var].values
                    matrix[i, :len(vals)] = vals[:T]

            aggregated[var] = {
                'mean': np.mean(matrix, axis=0),
                'p5': np.percentile(matrix, 5, axis=0),
                'p95': np.percentile(matrix, 95, axis=0),
            }

        return aggregated

    # ────────────────────────────────────────────────────
    # Convergence Diagnostics
    # ────────────────────────────────────────────────────

    @staticmethod
    def convergence_diagnostic(data: pd.DataFrame, burn_in: int,
                               variables: List[str]) -> Dict:
        """
        Report convergence diagnostics:
            - Mean over last 20% of data
            - Standard deviation over last 20%
            - Max absolute change in last 10 periods
        """
        diagnostics = {}
        for var in variables:
            if var not in data.columns:
                continue
            series = data[var].values
            n = len(series)
            last_20pct = series[max(0, int(0.8 * n)):]

            diagnostics[var] = {
                'ss_mean': float(np.nanmean(last_20pct)) if len(last_20pct) > 0 else 0.0,
                'ss_std': float(np.nanstd(last_20pct)) if len(last_20pct) > 0 else 0.0,
                'max_change_last10': float(np.nanmax(np.abs(np.diff(series[-10:]))))
                                     if len(series) > 10 else 0.0,
            }
        return diagnostics

    # ────────────────────────────────────────────────────
    # Plotting
    # ────────────────────────────────────────────────────

    @staticmethod
    def plot_irfs(scenario_results: Dict[str, Dict],
                  baseline_data: Dict,
                  cfg: CalibrationParams,
                  save_path: str = 'scientific_cbdc_irf_results.png') -> None:
        """
        Generate publication-quality IRF plots comparing
        all scenarios against the no-CBDC baseline.

        Panels:
            (i)   Trade flows
            (ii)  Exchange rate & overshooting
            (iii) Dollarization index
            (iv)  Asset shares
            (v)   Wealth allocation
            (vi)  Interest rate differential
            (vii) Welfare
        """
        fig = plt.figure(figsize=(22, 28))
        gs = GridSpec(4, 2, hspace=0.35, wspace=0.30)

        # Color scheme for scenarios
        colors = {
            Scenario.NO_CBDC: '#2c3e50',
            Scenario.NON_REMUNERATED_CBDC: '#e74c3c',
            Scenario.REMUNERATED_CBDC: '#3498db',
            Scenario.CBDC_FOREIGN_ACCESS: '#2ecc71',
            Scenario.CBDC_FOREIGN_RESTRICTED: '#9b59b6',
            Scenario.DOMESTIC_MONETARY_SHOCK: '#f39c12',
            Scenario.FOREIGN_INTEREST_RATE_SHOCK: '#1abc9c',
        }
        labels = {
            Scenario.NO_CBDC: 'No CBDC',
            Scenario.NON_REMUNERATED_CBDC: 'Non-remun. CBDC',
            Scenario.REMUNERATED_CBDC: 'Remun. CBDC',
            Scenario.CBDC_FOREIGN_ACCESS: 'CBDC + Foreign Access',
            Scenario.CBDC_FOREIGN_RESTRICTED: 'CBDC + Restricted',
            Scenario.DOMESTIC_MONETARY_SHOCK: 'Domestic Shock + CBDC',
            Scenario.FOREIGN_INTEREST_RATE_SHOCK: 'Foreign Shock + CBDC',
        }

        T = cfg.T_periods
        t_axis = np.arange(T)

        def _get_var(results, var):
            """Extract mean time series for variable."""
            if var in results:
                return results[var]['mean'][:T]
            return np.zeros(T)

        def _plot_panel(ax, var, title, ylabel, show_bands=True):
            """Plot one panel with all scenarios."""
            # Baseline
            base = _get_var(baseline_data, var)
            ax.plot(t_axis, base, color=colors[Scenario.NO_CBDC],
                    linewidth=2.0, label=labels[Scenario.NO_CBDC],
                    linestyle='--')

            for scen, data in scenario_results.items():
                if scen == Scenario.NO_CBDC:
                    continue
                mean = _get_var(data, var)
                c = colors.get(scen, '#7f8c8d')
                lbl = labels.get(scen, scen)
                ax.plot(t_axis, mean, color=c, linewidth=1.5, label=lbl)

                if show_bands and var in data:
                    p5 = data[var]['p5'][:T]
                    p95 = data[var]['p95'][:T]
                    ax.fill_between(t_axis, p5, p95, alpha=0.10, color=c)

            # Mark shock period
            ax.axvline(x=cfg.shock_period, color='gray', linestyle=':',
                       alpha=0.5, linewidth=0.8)
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_xlabel('Period', fontsize=10)
            ax.grid(True, alpha=0.3)

        # ── (i) Trade Flows ──
        ax1 = fig.add_subplot(gs[0, 0])
        _plot_panel(ax1, 'home_trade_balance',
                    '(i) Trade Balance (Home)', 'Trade Balance')
        ax1.legend(fontsize=7, loc='best', ncol=2)

        # ── (ii) Exchange Rate & Overshooting ──
        ax2 = fig.add_subplot(gs[0, 1])
        _plot_panel(ax2, 'exchange_rate',
                    '(ii) Exchange Rate & Overshooting', 'Exchange Rate E_t')

        # ── (iii) Dollarization Index ──
        ax3 = fig.add_subplot(gs[1, 0])
        _plot_panel(ax3, 'home_dollarization',
                    '(iii) Dollarization Index ω_t', 'ω_t = F_t / W_t')

        # ── (iv) Asset Shares ──
        ax4 = fig.add_subplot(gs[1, 1])
        # Plot deposit share and CBDC share for remunerated case
        for scen, data in scenario_results.items():
            c = colors.get(scen, '#7f8c8d')
            lbl = labels.get(scen, scen)
            dep = _get_var(data, 'home_deposit_share')
            cbdc = _get_var(data, 'home_cbdc_share')
            ax4.plot(t_axis, dep, color=c, linewidth=1.5,
                     label=f'{lbl} (Dep)', linestyle='-')
            if np.any(cbdc > 0.001):
                ax4.plot(t_axis, cbdc, color=c, linewidth=1.2,
                         label=f'{lbl} (CBDC)', linestyle='--')
        ax4.axvline(x=cfg.shock_period, color='gray', linestyle=':', alpha=0.5)
        ax4.set_title('(iv) Asset Shares: Deposits & CBDC', fontsize=13, fontweight='bold')
        ax4.set_ylabel('Portfolio Share', fontsize=11)
        ax4.set_xlabel('Period', fontsize=10)
        ax4.legend(fontsize=6, loc='best', ncol=2)
        ax4.grid(True, alpha=0.3)

        # ── (v) Wealth Allocation ──
        ax5 = fig.add_subplot(gs[2, 0])
        _plot_panel(ax5, 'home_wealth',
                    '(v) Household Wealth', 'Mean Wealth W_t')

        # ── (vi) Interest Rate Differential ──
        ax6 = fig.add_subplot(gs[2, 1])
        _plot_panel(ax6, 'interest_rate_differential',
                    '(vi) Interest Rate Differential (i_dom - i*)',
                    'Differential (pp)')

        # ── (vii) Welfare (cumulative discounted utility) ──
        ax7 = fig.add_subplot(gs[3, 0])
        _plot_panel(ax7, 'home_utility',
                    '(vii) Period Utility (Home)', 'U_t')

        # ── (viii) Monetary Autonomy Index ──
        ax8 = fig.add_subplot(gs[3, 1])
        _plot_panel(ax8, 'monetary_autonomy',
                    '(viii) Monetary Autonomy Index',
                    '|i_dom - i*|')

        fig.suptitle(
            'Two-Country CBDC ABM: Impulse Response Analysis\n'
            'Monte Carlo Averaged ({} runs, {} agents, {} periods)'.format(
                cfg.n_monte_carlo, cfg.N_agents, cfg.T_periods),
            fontsize=16, fontweight='bold', y=0.995
        )

        plt.savefig(save_path, dpi=200, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"[Metrics] Saved IRF plot to {save_path}")

    @staticmethod
    def print_welfare_table(welfare_results: Dict[str, Dict]) -> str:
        """
        Print formatted welfare comparison table.
        """
        lines = [
            "=" * 85,
            "WELFARE COMPARISON TABLE",
            "=" * 85,
            f"{'Scenario':<35} {'Home W':<15} {'Foreign W':<15} {'ΔW Home %':<10} {'ΔW For %':<10}",
            "-" * 85,
        ]

        baseline_home = welfare_results.get(Scenario.NO_CBDC, {}).get('home', 0.0)
        baseline_foreign = welfare_results.get(Scenario.NO_CBDC, {}).get('foreign', 0.0)

        for scen in Scenario.ALL:
            if scen in welfare_results:
                w_h = welfare_results[scen]['home']
                w_f = welfare_results[scen]['foreign']
                dw_h = Metrics.welfare_change(w_h, baseline_home)
                dw_f = Metrics.welfare_change(w_f, baseline_foreign)
                lbl = scen.replace('_', ' ').title()
                lines.append(f"{lbl:<35} {w_h:<15.4f} {w_f:<15.4f} {dw_h:<10.3f} {dw_f:<10.3f}")

        lines.append("=" * 85)
        return "\n".join(lines)

    @staticmethod
    def print_convergence_report(diagnostics: Dict, scenario: str) -> str:
        """Format convergence diagnostics."""
        lines = [
            f"\n--- Convergence Diagnostics: {scenario} ---",
            f"{'Variable':<30} {'SS Mean':<15} {'SS Std':<15} {'Max Δ (last 10)':<15}",
            "-" * 75,
        ]
        for var, stats in diagnostics.items():
            lines.append(
                f"{var:<30} {stats['ss_mean']:<15.6f} "
                f"{stats['ss_std']:<15.6f} {stats['max_change_last10']:<15.6f}"
            )
        return "\n".join(lines)
