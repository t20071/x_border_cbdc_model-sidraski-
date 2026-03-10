"""
Simulation Engine
==================

Manages:
    1. Steady-state computation (burn-in)
    2. Scenario execution
    3. Monte Carlo replication
    4. Data collection across runs

The simulation follows:
    Step 1: For each scenario, compute steady state.
    Step 2: Run T periods with scenario-specific configuration.
    Step 3: Repeat for n_monte_carlo independent draws.
    Step 4: Aggregate results and compute IRFs.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from config import CalibrationParams, Scenario, get_scenario_config
from environment import TwoCountryEnvironment
from metrics import Metrics


class Simulation:
    """
    Monte Carlo simulation engine for the two-country CBDC ABM.
    """

    def __init__(self, base_cfg: CalibrationParams = None):
        self.base_cfg = base_cfg or CalibrationParams()
        self.results: Dict[str, Dict] = {}
        self.welfare_results: Dict[str, Dict] = {}
        self.raw_mc_data: Dict[str, List[pd.DataFrame]] = {}  # Store raw MC runs
        self.steady_states: Dict[str, Dict] = {}               # Store per-scenario SS

    def run_all_scenarios(self) -> Dict[str, Dict]:
        """
        Run all seven scenarios with Monte Carlo averaging.

        Returns
        -------
        dict
            {scenario_name: {var: {'mean': arr, 'p5': arr, 'p95': arr}}}
        """
        print("=" * 70)
        print("TWO-COUNTRY OPEN-ECONOMY CBDC ABM")
        print("Monte Carlo Simulation Engine")
        print("=" * 70)

        from config import print_calibration_table
        print(print_calibration_table(self.base_cfg))
        print()

        for scenario in Scenario.ALL:
            print(f"\n{'─' * 60}")
            print(f"Running scenario: {scenario}")
            print(f"{'─' * 60}")

            cfg = get_scenario_config(scenario)
            mc_data, welfare, ss_ref = self._run_monte_carlo(cfg, scenario)

            # Aggregate across MC runs
            variables = list(mc_data[0].columns) if mc_data else []
            variables = [v for v in variables if v != 'period']

            aggregated = Metrics.aggregate_monte_carlo(mc_data, variables)
            self.results[scenario] = aggregated
            self.welfare_results[scenario] = welfare
            self.raw_mc_data[scenario] = mc_data
            self.steady_states[scenario] = ss_ref

            # Convergence diagnostics (on first MC run)
            if mc_data:
                key_vars = ['home_output', 'exchange_rate',
                            'home_consumption', 'home_dollarization']
                diag = Metrics.convergence_diagnostic(
                    mc_data[0], cfg.T_burn, key_vars)
                report = Metrics.print_convergence_report(diag, scenario)
                print(report)

        return self.results

    def _run_monte_carlo(self, cfg: CalibrationParams,
                         scenario: str) -> Tuple[List[pd.DataFrame], Dict, Dict]:
        """
        Run n_monte_carlo replications of a single scenario.

        Returns
        -------
        mc_results : list of DataFrames
        welfare : dict with means/stds
        ss_ref : dict of steady-state reference values (from first MC run)
        """
        mc_results = []
        welfare_home_list = []
        welfare_foreign_list = []
        ss_ref = {}  # Store steady-state from first MC run

        for mc in range(cfg.n_monte_carlo):
            # Unique seed per MC run for reproducibility
            seed = cfg.seed + mc * 1000
            rng = np.random.default_rng(seed)

            # Create environment
            env = TwoCountryEnvironment(cfg, scenario, rng)

            # ── Phase 1: Steady-state (burn-in) ──
            ss = env.compute_steady_state(
                max_iter=cfg.T_burn,
                tol=cfg.ss_tolerance,
            )

            if mc == 0:
                conv_status = "CONVERGED" if ss.get('converged', False) else "NOT CONVERGED"
                print(f"  MC=0 steady state: {conv_status} "
                      f"(iter={ss.get('iterations', '?')})")
                # Capture the steady-state values from the environment
                ss_ref = env._collect_state()
                ss_ref['converged'] = ss.get('converged', False)
                ss_ref['iterations'] = ss.get('iterations', 0)

            # ── Phase 2: Simulation ──
            records = []
            env.t = 0  # Reset time counter

            for t in range(cfg.T_periods):
                state = env.step()
                records.append(state)

            df = pd.DataFrame(records)
            mc_results.append(df)

            # ── Welfare computation ──
            u_home = df['home_utility'].values
            u_foreign = df['foreign_utility'].values
            w_home = Metrics.compute_welfare(u_home, cfg.beta)
            w_foreign = Metrics.compute_welfare(u_foreign, cfg.beta)
            welfare_home_list.append(w_home)
            welfare_foreign_list.append(w_foreign)

            if (mc + 1) % 10 == 0 or mc == 0:
                print(f"  MC run {mc + 1}/{cfg.n_monte_carlo} completed")

        welfare = {
            'home': float(np.mean(welfare_home_list)),
            'foreign': float(np.mean(welfare_foreign_list)),
            'home_std': float(np.std(welfare_home_list)),
            'foreign_std': float(np.std(welfare_foreign_list)),
        }

        return mc_results, welfare, ss_ref

    def generate_output(self, save_path: str = 'scientific_cbdc_irf_results.png') -> None:
        """
        Generate all output: plots, tables, diagnostics.
        """
        if not self.results:
            print("[Simulation] No results to plot. Run scenarios first.")
            return

        cfg = self.base_cfg

        # ── Baseline for IRF comparison ──
        baseline = self.results.get(Scenario.NO_CBDC, {})

        # ── Scenario results (excluding baseline) ──
        scenarios = {k: v for k, v in self.results.items()}

        # ── Generate IRF plot ──
        Metrics.plot_irfs(scenarios, baseline, cfg, save_path)

        # ── Welfare table ──
        welfare_table = Metrics.print_welfare_table(self.welfare_results)
        print("\n" + welfare_table)

        # ── Summary statistics ──
        self._print_summary()

    def _print_summary(self) -> None:
        """Print key summary statistics across scenarios."""
        print("\n" + "=" * 85)
        print("SUMMARY: KEY METRICS ACROSS SCENARIOS")
        print("=" * 85)

        cfg = self.base_cfg
        shock_idx = min(cfg.shock_period + 10, cfg.T_periods - 1)

        header = (f"{'Scenario':<35} {'ER':<8} {'Dollar.':<8} "
                  f"{'i_diff':<8} {'Auton.':<8} {'TB':<8}")
        print(header)
        print("-" * 85)

        for scen in Scenario.ALL:
            if scen not in self.results:
                continue
            data = self.results[scen]

            def _val(var, idx=shock_idx):
                if var in data:
                    arr = data[var]['mean']
                    if idx < len(arr):
                        return arr[idx]
                return np.nan

            er = _val('exchange_rate')
            dol = _val('home_dollarization')
            i_d = _val('interest_rate_differential')
            aut = _val('monetary_autonomy')
            tb = _val('home_trade_balance')

            lbl = scen.replace('_', ' ').title()[:34]
            print(f"{lbl:<35} {er:<8.4f} {dol:<8.4f} "
                  f"{i_d:<8.4f} {aut:<8.4f} {tb:<8.4f}")

        print("=" * 85)
        print(f"Note: Values at period {shock_idx} "
              f"(10 periods after shock at t={cfg.shock_period})")
