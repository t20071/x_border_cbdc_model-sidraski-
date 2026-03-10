"""
CSV Data Exporter
==================

Exports simulation results to four structured CSV files:

    1. macro_variables.csv   – Output, consumption, inflation, interest rates, FX
    2. portfolio_shares.csv  – Deposit, CBDC, foreign, cash allocations
    3. trade_flows.csv       – Exports, imports, trade balance
    4. welfare_metrics.csv   – Discounted welfare and percentage changes

Each CSV contains Monte Carlo averaged data (mean, p5, p95)
across all scenarios and time periods.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List
from config import CalibrationParams, Scenario


class CSVExporter:
    """
    Exports model results to publication-ready CSV files.
    """

    def __init__(self, results: Dict[str, Dict],
                 welfare_results: Dict[str, Dict],
                 steady_states: Dict[str, Dict],
                 cfg: CalibrationParams,
                 output_dir: str = '.'):
        self.results = results
        self.welfare = welfare_results
        self.steady_states = steady_states
        self.cfg = cfg
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def export_all(self) -> List[str]:
        """
        Export all four CSV files.

        Returns list of saved file paths.
        """
        paths = []
        paths.append(self._export_macro_variables())
        paths.append(self._export_portfolio_shares())
        paths.append(self._export_trade_flows())
        paths.append(self._export_welfare_metrics())
        return paths

    # ────────────────────────────────────────────────────
    # 1. Macro Variables
    # ────────────────────────────────────────────────────

    def _export_macro_variables(self) -> str:
        """
        Columns: scenario, period, home_output, foreign_output,
                 home_consumption, foreign_consumption,
                 home_inflation, foreign_price_level,
                 home_policy_rate, foreign_policy_rate,
                 home_deposit_rate, exchange_rate,
                 exchange_rate_change, home_capital,
                 home_wealth, foreign_wealth,
                 interest_rate_differential, monetary_autonomy,
                 uip_baseline, uip_modified
        """
        rows = []
        T = self.cfg.T_periods

        for scen in Scenario.ALL:
            if scen not in self.results:
                continue
            data = self.results[scen]

            for t in range(T):
                row = {
                    'scenario': scen,
                    'period': t,
                }
                macro_vars = [
                    'home_output', 'foreign_output',
                    'home_consumption', 'foreign_consumption',
                    'home_inflation', 'home_price_level', 'foreign_price_level',
                    'home_policy_rate', 'foreign_policy_rate',
                    'home_deposit_rate', 'foreign_deposit_rate',
                    'exchange_rate', 'exchange_rate_change',
                    'expected_depreciation',
                    'home_capital', 'home_wealth', 'foreign_wealth',
                    'interest_rate_differential', 'monetary_autonomy',
                    'uip_baseline', 'uip_modified',
                    'i_dom_effective',
                    'home_output_gap', 'home_wage',
                    'net_capital_outflows',
                ]
                for var in macro_vars:
                    if var in data:
                        arr = data[var]['mean']
                        row[f'{var}_mean'] = arr[t] if t < len(arr) else np.nan
                        row[f'{var}_p5'] = data[var]['p5'][t] if t < len(data[var]['p5']) else np.nan
                        row[f'{var}_p95'] = data[var]['p95'][t] if t < len(data[var]['p95']) else np.nan
                    else:
                        row[f'{var}_mean'] = np.nan
                        row[f'{var}_p5'] = np.nan
                        row[f'{var}_p95'] = np.nan
                rows.append(row)

        df = pd.DataFrame(rows)
        path = os.path.join(self.output_dir, 'macro_variables.csv')
        df.to_csv(path, index=False, float_format='%.8f')
        print(f"[Export] Saved {path}  ({len(df)} rows)")
        return path

    # ────────────────────────────────────────────────────
    # 2. Portfolio Shares
    # ────────────────────────────────────────────────────

    def _export_portfolio_shares(self) -> str:
        """
        Columns: scenario, period,
                 home_deposit_share, home_cbdc_share,
                 home_foreign_share, home_cash_share,
                 home_dollarization,
                 home_deposits, home_cbdc, home_bonds_domestic,
                 home_bonds_foreign, home_cash,
                 foreign_deposit_share, foreign_cbdc_share,
                 foreign_deposits, foreign_cbdc,
                 foreign_bonds_foreign
        """
        rows = []
        T = self.cfg.T_periods

        for scen in Scenario.ALL:
            if scen not in self.results:
                continue
            data = self.results[scen]

            for t in range(T):
                row = {'scenario': scen, 'period': t}
                portfolio_vars = [
                    'home_deposit_share', 'home_cbdc_share',
                    'home_foreign_share', 'home_cash_share',
                    'home_dollarization',
                    'home_deposits', 'home_cbdc',
                    'home_bonds_domestic', 'home_bonds_foreign',
                    'home_cash',
                    'foreign_deposit_share', 'foreign_cbdc_share',
                    'foreign_deposits', 'foreign_cbdc',
                    'foreign_bonds_foreign',
                    'home_liquidity',
                ]
                for var in portfolio_vars:
                    if var in data:
                        arr = data[var]['mean']
                        row[f'{var}_mean'] = arr[t] if t < len(arr) else np.nan
                        row[f'{var}_p5'] = data[var]['p5'][t] if t < len(data[var]['p5']) else np.nan
                        row[f'{var}_p95'] = data[var]['p95'][t] if t < len(data[var]['p95']) else np.nan
                    else:
                        row[f'{var}_mean'] = np.nan
                        row[f'{var}_p5'] = np.nan
                        row[f'{var}_p95'] = np.nan
                rows.append(row)

        df = pd.DataFrame(rows)
        path = os.path.join(self.output_dir, 'portfolio_shares.csv')
        df.to_csv(path, index=False, float_format='%.8f')
        print(f"[Export] Saved {path}  ({len(df)} rows)")
        return path

    # ────────────────────────────────────────────────────
    # 3. Trade Flows
    # ────────────────────────────────────────────────────

    def _export_trade_flows(self) -> str:
        """
        Columns: scenario, period,
                 home_exports, home_imports, home_trade_balance,
                 foreign_exports, foreign_imports, foreign_trade_balance,
                 exchange_rate
        """
        rows = []
        T = self.cfg.T_periods

        for scen in Scenario.ALL:
            if scen not in self.results:
                continue
            data = self.results[scen]

            for t in range(T):
                row = {'scenario': scen, 'period': t}
                trade_vars = [
                    'home_exports', 'home_imports', 'home_trade_balance',
                    'foreign_exports', 'foreign_imports', 'foreign_trade_balance',
                    'exchange_rate',
                ]
                for var in trade_vars:
                    if var in data:
                        arr = data[var]['mean']
                        row[f'{var}_mean'] = arr[t] if t < len(arr) else np.nan
                        row[f'{var}_p5'] = data[var]['p5'][t] if t < len(data[var]['p5']) else np.nan
                        row[f'{var}_p95'] = data[var]['p95'][t] if t < len(data[var]['p95']) else np.nan
                    else:
                        row[f'{var}_mean'] = np.nan
                        row[f'{var}_p5'] = np.nan
                        row[f'{var}_p95'] = np.nan
                rows.append(row)

        df = pd.DataFrame(rows)
        path = os.path.join(self.output_dir, 'trade_flows.csv')
        df.to_csv(path, index=False, float_format='%.8f')
        print(f"[Export] Saved {path}  ({len(df)} rows)")
        return path

    # ────────────────────────────────────────────────────
    # 4. Welfare Metrics
    # ────────────────────────────────────────────────────

    def _export_welfare_metrics(self) -> str:
        """
        One row per scenario:
            scenario, home_welfare, foreign_welfare,
            home_welfare_std, foreign_welfare_std,
            home_welfare_change_pct, foreign_welfare_change_pct,
            ss_home_output, ss_exchange_rate, ss_dollarization
        """
        rows = []

        baseline_h = self.welfare.get(Scenario.NO_CBDC, {}).get('home', 0.0)
        baseline_f = self.welfare.get(Scenario.NO_CBDC, {}).get('foreign', 0.0)

        for scen in Scenario.ALL:
            if scen not in self.welfare:
                continue
            w = self.welfare[scen]
            dw_h = ((w['home'] - baseline_h) / max(abs(baseline_h), 1e-10)) * 100
            dw_f = ((w['foreign'] - baseline_f) / max(abs(baseline_f), 1e-10)) * 100

            row = {
                'scenario': scen,
                'home_welfare': w['home'],
                'foreign_welfare': w['foreign'],
                'home_welfare_std': w.get('home_std', 0.0),
                'foreign_welfare_std': w.get('foreign_std', 0.0),
                'home_welfare_change_pct': dw_h,
                'foreign_welfare_change_pct': dw_f,
            }

            # Append steady-state reference values if available
            ss = self.steady_states.get(scen, {})
            for ss_var in ['home_output', 'exchange_rate', 'home_dollarization',
                           'home_consumption', 'home_policy_rate', 'home_deposit_rate',
                           'home_deposits', 'home_cbdc', 'home_bonds_domestic',
                           'home_cash', 'home_trade_balance']:
                row[f'ss_{ss_var}'] = ss.get(ss_var, np.nan)

            rows.append(row)

        df = pd.DataFrame(rows)
        path = os.path.join(self.output_dir, 'welfare_metrics.csv')
        df.to_csv(path, index=False, float_format='%.8f')
        print(f"[Export] Saved {path}  ({len(df)} rows)")
        return path
