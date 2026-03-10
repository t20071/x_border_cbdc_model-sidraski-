"""
Two-Country Environment
========================

Manages the interaction between Home and Foreign economies:
    - Exchange rate dynamics (Dornbusch 1976 overshooting)
    - Capital flows
    - Trade linkages
    - Modified UIP condition
    - Steady-state computation

Exchange rate law of motion:
    E_{t+1} = E_t + η (NetCapitalOutflows_t) + ε_t

Modified UIP:
    i_t^dom = i_t^* + E_t(ΔE/E) + ρ_t

With CBDC:
    i_t^dom = max(i_t^d, i_t^c)
    i_t^c - i_t^* = E_t(ΔE/E) + ρ_t^global   (if foreign access)
"""

import numpy as np
from config import CalibrationParams, Scenario
from agents.households import Households
from agents.firms import Firms
from agents.commercial_banks import CommercialBanks
from agents.central_bank import CentralBank


class TwoCountryEnvironment:
    """
    Complete two-country open-economy environment.

    Coordinates agent interactions and enforces
    general equilibrium consistency.
    """

    def __init__(self, cfg: CalibrationParams, scenario: str, rng: np.random.Generator):
        self.cfg = cfg
        self.scenario = scenario
        self.rng = rng
        self.t = 0

        # ── Exchange rate ──
        self.exchange_rate = 1.0  # Normalized
        self.exchange_rate_change = 0.0
        self.expected_depreciation = 0.0

        # ── Instantiate agents ──
        self.households_home = Households(cfg, 'home', rng)
        self.households_foreign = Households(cfg, 'foreign', rng)
        self.firms_home = Firms(cfg, 'home', rng)
        self.firms_foreign = Firms(cfg, 'foreign', rng)
        self.banks_home = CommercialBanks(cfg, 'home', rng)
        self.banks_foreign = CommercialBanks(cfg, 'foreign', rng)
        self.cb_home = CentralBank(cfg, 'home', rng)
        self.cb_foreign = CentralBank(cfg, 'foreign', rng)

        # ── Configure CBDC policy ──
        self.cb_home.set_cbdc_policy(
            cbdc_enabled=cfg.cbdc_enabled,
            cbdc_remunerated=cfg.cbdc_remunerated,
            cbdc_rate=cfg.i_cbdc,
            foreign_access=cfg.cbdc_foreign_access,
            foreign_restriction=cfg.foreign_access_restriction,
        )
        self.cb_foreign.set_cbdc_policy(
            cbdc_enabled=False,  # Only home country introduces CBDC
            cbdc_remunerated=False,
            cbdc_rate=0.0,
            foreign_access=False,
            foreign_restriction=0.0,
        )

        # ── Capital flow tracking ──
        self.net_capital_outflows_home = 0.0
        self.net_capital_outflows_foreign = 0.0

        # ── Mode ──
        self.deterministic = False  # Suppress stochastic shocks for SS

        # ── Steady state reference ──
        self.steady_state = None
        self.price_level_prev_home = 1.0
        self.price_level_prev_foreign = 1.0
        self.potential_output_home = self.firms_home.output
        self.potential_output_foreign = self.firms_foreign.output

    def compute_steady_state(self, max_iter: int = None, tol: float = None) -> dict:
        """
        Iterate the model without shocks until convergence.

        Returns steady-state aggregates for all variables.
        """
        if max_iter is None:
            max_iter = self.cfg.ss_max_iter
        if tol is None:
            tol = self.cfg.ss_tolerance

        prev_values = None
        converged = False
        # Track windowed convergence (average over last N iterations)
        history = []

        for iteration in range(max_iter):
            self.deterministic = True
            self._step_economy(apply_shock=False)

            current = self._collect_state()
            history.append(current)

            # Check convergence using windowed average (last 10 vs prior 10)
            if len(history) >= 20:
                keys = ['home_output', 'foreign_output',
                        'home_consumption', 'foreign_consumption']
                recent = {k: np.mean([h[k] for h in history[-10:]]) for k in keys}
                prior = {k: np.mean([h[k] for h in history[-20:-10]]) for k in keys}
                max_change = max(
                    abs(recent[k] - prior[k]) / max(abs(prior[k]), 1e-10)
                    for k in keys
                )
                if max_change < tol:
                    converged = True
                    break

        self.steady_state = self._collect_state()
        self.steady_state['converged'] = converged
        self.steady_state['iterations'] = iteration + 1

        # Store potential output at steady state
        self.potential_output_home = self.firms_home.output
        self.potential_output_foreign = self.firms_foreign.output

        # Switch back to stochastic mode
        self.deterministic = False

        return self.steady_state

    def step(self) -> dict:
        """
        Advance the environment by one period.

        Returns current-period aggregate state.
        """
        # ── Apply scenario-specific shocks ──
        apply_shock = False
        if self.t == self.cfg.shock_period:
            if self.scenario == Scenario.DOMESTIC_MONETARY_SHOCK:
                self.cb_home.apply_shock('domestic_rate', self.cfg.domestic_rate_shock)
                apply_shock = True
            elif self.scenario == Scenario.FOREIGN_INTEREST_RATE_SHOCK:
                self.cb_foreign.apply_shock('foreign_rate', self.cfg.foreign_rate_shock)
                apply_shock = True

        self._step_economy(apply_shock=False)  # Shock already applied above
        self.t += 1
        return self._collect_state()

    def _step_economy(self, apply_shock: bool = False) -> None:
        """
        Core economic step: all agents interact simultaneously.
        """
        cfg = self.cfg

        # ═══════════════════════════════════════════════════
        # 1. FIRMS PRODUCE
        # ═══════════════════════════════════════════════════
        self.firms_home.step(
            exchange_rate=self.exchange_rate,
            foreign_output=self.firms_foreign.output,
            aggregate_labor=float(np.mean(self.households_home.labor_supply)),
            interest_rate=self.cb_home.policy_rate,
            deterministic=self.deterministic,
        )
        self.firms_foreign.step(
            exchange_rate=self.exchange_rate,
            foreign_output=self.firms_home.output,
            aggregate_labor=float(np.mean(self.households_foreign.labor_supply)),
            interest_rate=self.cb_foreign.policy_rate,
            deterministic=self.deterministic,
        )

        # ═══════════════════════════════════════════════════
        # 2. HOUSEHOLDS: CONSUMPTION & PORTFOLIO
        # ═══════════════════════════════════════════════════

        # Income from firms
        income_home = (self.firms_home.profits / cfg.N_agents) * np.ones(cfg.N_agents)
        income_foreign = (self.firms_foreign.profits / cfg.N_agents) * np.ones(cfg.N_agents)

        # Consumption
        self.households_home.optimal_consumption(
            wage=self.firms_home.wage,
            income=income_home,
            interest_rate=self.banks_home.deposit_rate,
        )
        self.households_foreign.optimal_consumption(
            wage=self.firms_foreign.wage,
            income=income_foreign,
            interest_rate=self.banks_foreign.deposit_rate,
        )

        # Portfolio allocation
        exchange_vol = cfg.sigma_E * (1.0 + 0.1 * abs(self.exchange_rate_change))

        self.households_home.portfolio_allocation(
            i_deposit=self.banks_home.deposit_rate,
            i_cbdc=self.cb_home.cbdc_rate,
            i_policy=self.cb_home.policy_rate,
            i_foreign=self.cb_foreign.policy_rate,
            expected_depreciation=self.expected_depreciation,
            exchange_rate_vol=exchange_vol,
            cbdc_enabled=cfg.cbdc_enabled,
            foreign_access=False,  # Home agents don't face restriction
            foreign_restriction=1.0,
        )
        self.households_foreign.portfolio_allocation(
            i_deposit=self.banks_foreign.deposit_rate,
            i_cbdc=self.cb_home.cbdc_rate if cfg.cbdc_foreign_access else 0.0,
            i_policy=self.cb_foreign.policy_rate,
            i_foreign=self.cb_home.policy_rate,
            expected_depreciation=-self.expected_depreciation,  # Inverse for foreign
            exchange_rate_vol=exchange_vol,
            cbdc_enabled=cfg.cbdc_foreign_access,  # Foreign can hold home CBDC
            foreign_access=cfg.cbdc_foreign_access,
            foreign_restriction=cfg.foreign_access_restriction,
        )

        # ═══════════════════════════════════════════════════
        # 3. BANKING SECTOR
        # ═══════════════════════════════════════════════════
        agg_home = self.households_home.aggregate()
        agg_foreign = self.households_foreign.aggregate()

        self.banks_home.step(
            aggregate_deposits=agg_home['deposits'] * cfg.N_agents,
            aggregate_cbdc=agg_home['cbdc'] * cfg.N_agents,
            policy_rate=self.cb_home.policy_rate,
            cbdc_rate=self.cb_home.cbdc_rate,
            cbdc_enabled=cfg.cbdc_enabled,
        )
        self.banks_foreign.step(
            aggregate_deposits=agg_foreign['deposits'] * cfg.N_agents,
            aggregate_cbdc=agg_foreign['cbdc'] * cfg.N_agents if cfg.cbdc_foreign_access else 0.0,
            policy_rate=self.cb_foreign.policy_rate,
            cbdc_rate=0.0,
            cbdc_enabled=False,
        )

        # ═══════════════════════════════════════════════════
        # 4. CAPITAL FLOWS & EXCHANGE RATE
        # ═══════════════════════════════════════════════════

        # Net capital outflows from home:
        #   = home agents buying foreign bonds - foreign agents buying home bonds
        home_foreign_bonds = agg_home['bonds_foreign'] * cfg.N_agents
        foreign_home_bonds = agg_foreign['bonds_foreign'] * cfg.N_agents
        # Trade balance also affects capital account
        self.net_capital_outflows_home = (
            home_foreign_bonds - foreign_home_bonds
            - self.firms_home.trade_balance
        )
        self.net_capital_outflows_foreign = -self.net_capital_outflows_home

        # Exchange rate dynamics (Dornbusch 1976):
        # E_{t+1} = E_t + η * NetCapitalOutflows + ε
        er_shock = 0.0 if self.deterministic else cfg.sigma_E / np.sqrt(252) * self.rng.standard_normal()
        old_E = self.exchange_rate
        self.exchange_rate += (cfg.eta_er * self.net_capital_outflows_home + er_shock)
        self.exchange_rate = max(self.exchange_rate, 0.3)  # Floor
        self.exchange_rate = min(self.exchange_rate, 2.5)  # Cap

        self.exchange_rate_change = (self.exchange_rate - old_E) / max(old_E, 1e-6)

        # Expected depreciation (adaptive expectations):
        self.expected_depreciation = 0.7 * self.expected_depreciation + 0.3 * self.exchange_rate_change

        # ═══════════════════════════════════════════════════
        # 5. CENTRAL BANKS
        # ═══════════════════════════════════════════════════
        self.cb_home.step(
            price_level=self.firms_home.price_level,
            prev_price_level=self.price_level_prev_home,
            output=self.firms_home.output,
            potential_output=self.potential_output_home,
            aggregate_cbdc=agg_home['cbdc'] * cfg.N_agents,
            net_capital_outflows=self.net_capital_outflows_home,
        )
        self.cb_foreign.step(
            price_level=self.firms_foreign.price_level,
            prev_price_level=self.price_level_prev_foreign,
            output=self.firms_foreign.output,
            potential_output=self.potential_output_foreign,
            aggregate_cbdc=0.0,
            net_capital_outflows=self.net_capital_outflows_foreign,
        )

        self.price_level_prev_home = self.firms_home.price_level
        self.price_level_prev_foreign = self.firms_foreign.price_level

        # ═══════════════════════════════════════════════════
        # 6. WEALTH UPDATE
        # ═══════════════════════════════════════════════════
        taxes_home = 0.0  # Can be extended
        taxes_foreign = 0.0

        self.households_home.update_wealth(
            i_deposit=self.banks_home.deposit_rate,
            i_cbdc=self.cb_home.cbdc_rate,
            i_policy=self.cb_home.policy_rate,
            i_foreign=self.cb_foreign.policy_rate,
            exchange_rate_change=self.exchange_rate_change,
            wage=self.firms_home.wage,
            profits=self.firms_home.profits / cfg.N_agents,
            taxes=taxes_home,
        )
        self.households_foreign.update_wealth(
            i_deposit=self.banks_foreign.deposit_rate,
            i_cbdc=self.cb_home.cbdc_rate if cfg.cbdc_foreign_access else 0.0,
            i_policy=self.cb_foreign.policy_rate,
            i_foreign=self.cb_home.policy_rate,
            exchange_rate_change=-self.exchange_rate_change,
            wage=self.firms_foreign.wage,
            profits=self.firms_foreign.profits / cfg.N_agents,
            taxes=taxes_foreign,
        )

        # Compute utility
        self.households_home.compute_utility()
        self.households_foreign.compute_utility()

    def _collect_state(self) -> dict:
        """Collect full aggregate state for recording."""
        h_home = self.households_home.aggregate()
        h_foreign = self.households_foreign.aggregate()
        f_home = self.firms_home.aggregate()
        f_foreign = self.firms_foreign.aggregate()
        b_home = self.banks_home.aggregate()
        b_foreign = self.banks_foreign.aggregate()
        cb_home = self.cb_home.aggregate()
        cb_foreign = self.cb_foreign.aggregate()

        # Effective domestic return (modified UIP)
        if self.cfg.cbdc_enabled:
            i_dom_effective = max(b_home['deposit_rate'], cb_home['cbdc_rate'])
        else:
            i_dom_effective = b_home['deposit_rate']

        # UIP deviation
        uip_baseline = (cb_home['policy_rate']
                        - cb_foreign['policy_rate']
                        - self.expected_depreciation
                        - self.cfg.risk_premium)
        uip_modified = (i_dom_effective
                        - cb_foreign['policy_rate']
                        - self.expected_depreciation
                        - self.cfg.risk_premium)

        # Monetary autonomy index: |i_dom - i*|
        autonomy = abs(i_dom_effective - cb_foreign['policy_rate'])

        state = {
            'period': self.t,
            'exchange_rate': self.exchange_rate,
            'exchange_rate_change': self.exchange_rate_change,
            'expected_depreciation': self.expected_depreciation,
            'net_capital_outflows': self.net_capital_outflows_home,

            # Home household aggregates
            'home_consumption': h_home['consumption'],
            'home_wealth': h_home['wealth'],
            'home_deposits': h_home['deposits'],
            'home_cbdc': h_home['cbdc'],
            'home_bonds_domestic': h_home['bonds_domestic'],
            'home_bonds_foreign': h_home['bonds_foreign'],
            'home_cash': h_home['cash'],
            'home_dollarization': h_home['dollarization'],
            'home_utility': h_home['utility'],
            'home_liquidity': h_home['liquidity'],
            'home_deposit_share': h_home['deposit_share'],
            'home_cbdc_share': h_home['cbdc_share'],
            'home_foreign_share': h_home['foreign_share'],
            'home_cash_share': h_home['cash_share'],

            # Foreign household aggregates
            'foreign_consumption': h_foreign['consumption'],
            'foreign_wealth': h_foreign['wealth'],
            'foreign_deposits': h_foreign['deposits'],
            'foreign_cbdc': h_foreign['cbdc'],
            'foreign_bonds_foreign': h_foreign['bonds_foreign'],
            'foreign_dollarization': h_foreign['dollarization'],
            'foreign_utility': h_foreign['utility'],
            'foreign_deposit_share': h_foreign['deposit_share'],
            'foreign_cbdc_share': h_foreign['cbdc_share'],

            # Firms
            'home_output': f_home['output'],
            'foreign_output': f_foreign['output'],
            'home_wage': f_home['wage'],
            'home_exports': f_home['exports'],
            'home_imports': f_home['imports'],
            'home_trade_balance': f_home['trade_balance'],
            'foreign_exports': f_foreign['exports'],
            'foreign_imports': f_foreign['imports'],
            'foreign_trade_balance': f_foreign['trade_balance'],
            'home_price_level': f_home['price_level'],
            'foreign_price_level': f_foreign['price_level'],
            'home_capital': f_home['capital'],

            # Banks
            'home_bank_deposits': b_home['deposits'],
            'home_bank_loans': b_home['loans'],
            'home_deposit_rate': b_home['deposit_rate'],
            'home_lending_rate': b_home['lending_rate'],
            'home_cb_borrowing': b_home['cb_borrowing'],
            'home_bank_profit': b_home['profit'],
            'foreign_deposit_rate': b_foreign['deposit_rate'],

            # Central banks
            'home_policy_rate': cb_home['policy_rate'],
            'foreign_policy_rate': cb_foreign['policy_rate'],
            'home_cbdc_rate': cb_home['cbdc_rate'],
            'home_cbdc_supply': cb_home['cbdc_supply'],
            'home_inflation': cb_home['inflation'],
            'home_output_gap': cb_home['output_gap'],
            'home_foreign_reserves': cb_home['foreign_reserves'],

            # UIP and arbitrage
            'i_dom_effective': i_dom_effective,
            'uip_baseline': uip_baseline,
            'uip_modified': uip_modified,
            'interest_rate_differential': i_dom_effective - cb_foreign['policy_rate'],
            'monetary_autonomy': autonomy,
        }
        return state
