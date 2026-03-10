# Documentation: Two-Country Open-Economy CBDC Agent-Based Model

## Table of Contents

1. [Overview](#1-overview)
2. [Code Structure](#2-code-structure)
3. [Inputs: Parameters, Shocks, and Scenarios](#3-inputs-parameters-shocks-and-scenarios)
4. [Agent Definitions](#4-agent-definitions)
5. [Agent Behaviors and Connections](#5-agent-behaviors-and-connections)
6. [Utility Function and Budget Constraint](#6-utility-function-and-budget-constraint)
7. [Arbitrage Condition: UIP with CBDC](#7-arbitrage-condition-uip-with-cbdc)
8. [Outputs: Generation and Storage](#8-outputs-generation-and-storage)
9. [References](#9-references)

---

## 1. Overview

This model is a **two-country open-economy Agent-Based Model (ABM)** designed to evaluate the macroeconomic effects of central bank digital currency (CBDC) introduction. It integrates six foundational theoretical frameworks:

| Framework | Application |
|---|---|
| Sidrauski (1967) | Money-in-utility household preferences |
| Obstfeld & Rogoff (1996) | Two-country open-economy structure |
| Calvo & Végh (1992) | Currency substitution and price stickiness |
| Ize & Levy-Yeyati (2003) | Financial dollarization and portfolio choice |
| Dornbusch (1976) | Exchange rate overshooting dynamics |
| Brunnermeier & Niepelt (2019) | CBDC impact on banking intermediation |

The model evaluates **7 policy scenarios** across two countries (Home and Foreign) with heterogeneous households, representative firms, a commercial banking sector, and a central bank in each country.

---

## 2. Code Structure

```
claude-03/
├── config.py              # Calibration parameters, scenario definitions
├── agents/
│   ├── __init__.py        # Package exports
│   ├── households.py      # Vectorized household sector (N agents)
│   ├── firms.py           # Representative firm with Cobb-Douglas production
│   ├── commercial_banks.py# Banking sector with deposit-CBDC competition
│   └── central_bank.py   # Monetary policy (Taylor rule) and CBDC policy
├── environment.py         # Two-country GE environment, exchange rate dynamics
├── metrics.py             # IRF computation, welfare, convergence diagnostics
├── simulation.py          # Monte Carlo simulation engine
├── export_csv.py          # CSV data exporter (4 structured files)
├── csv_figures.py         # Figure generator reading from CSV files
├── figures.py             # In-memory figure generator (publication quality)
├── findings.py            # Automated findings.txt generator
├── main.py                # Entry point: orchestrates simulation → export → figures
└── documentation.md       # This file
```

### Module Responsibilities

| Module | Role |
|---|---|
| `config.py` | `CalibrationParams` dataclass with all model parameters; `Scenario` class enumerating 7 scenarios; `get_scenario_config()` factory function |
| `agents/households.py` | `Households` class: vectorized (N,) arrays for wealth, deposits, CBDC, bonds, cash; MIU utility; mean-variance portfolio allocation; dollarization index |
| `agents/firms.py` | `Firms` class: Cobb-Douglas production, trade flows (exports/imports), Calvo price stickiness, capital accumulation |
| `agents/commercial_banks.py` | `CommercialBanks` class: deposit collection, loan supply (κD), deposit rate competition with CBDC, Brunnermeier-Niepelt mechanism |
| `agents/central_bank.py` | `CentralBank` class: Taylor rule monetary policy, CBDC rate setting, persistent rate shocks (AR(1)), foreign reserve dynamics |
| `environment.py` | `TwoCountryEnvironment`: coordinates all agents, computes steady state (deterministic burn-in), applies shocks, Dornbusch exchange rate dynamics |
| `simulation.py` | `Simulation`: Monte Carlo engine running N_mc replications per scenario, aggregating results (mean, p5, p95) |
| `export_csv.py` | `CSVExporter`: writes macro_variables.csv, portfolio_shares.csv, trade_flows.csv, welfare_metrics.csv |
| `csv_figures.py` | `generate_figures_from_csv()`: reads CSVs and produces 6 publication-quality PNG figures |
| `main.py` | Entry point: creates timestamped output folder, runs simulation, exports CSVs, generates figures, writes findings.txt |

---

## 3. Inputs: Parameters, Shocks, and Scenarios

### 3.1 Calibration Parameters

| Parameter | Symbol | Value | Range | Source |
|---|---|---|---|---|
| Discount factor | β | 0.97 | [0.96, 0.99] | Standard macro |
| CRRA coefficient | σ | 1.5 | [1.0, 2.0] | Risk aversion |
| Portfolio risk aversion | γ | 3.0 | [2.0, 5.0] | Mean-variance |
| Liquidity preference | θ | 0.05 | [0.01, 0.10] | Sidrauski (1967) |
| Deposit weight in L | α_d | 0.50 | — | Liquidity aggregator |
| CBDC weight in L | α_c | 0.35 | — | Liquidity aggregator |
| Cash weight in L | α_m | 0.15 | — | Liquidity aggregator |
| Capital share | α | 0.33 | — | Cobb-Douglas |
| Home TFP | A_H | 1.00 | — | Normalized |
| Foreign TFP | A_F | 0.95 | — | Slight asymmetry |
| Depreciation | δ | 0.05 | — | Standard |
| Loan-to-deposit ratio | κ | 0.90 | [0.80, 1.00] | Brunnermeier-Niepelt |
| Rate adjustment speed | ψ | 1.0 | [0.50, 1.50] | Banking competition |
| Reserve requirement | rr | 0.10 | — | Regulatory |
| Exchange rate volatility | σ_E | 0.10 | [0.05, 0.15] | Annual |
| Trade elasticity | η | 0.30 | [0.10, 0.50] | Obstfeld-Rogoff |
| ER capital flow response | η_er | 0.005 | — | Dornbusch |
| Price rigidity (Calvo) | φ | 0.70 | — | Calvo-Végh |
| Foreign risk-free rate | i* | 0.03 | — | |
| Home policy rate | i_H | 0.04 | — | |
| Country risk premium | ρ | 0.02 | — | EM calibration |
| Initial dollarization | ω₀ | 0.20 | — | Ize-Levy-Yeyati |
| Export scale | χ | 0.15 | — | Trade calibration |
| Import share | m | 0.20 | — | Trade calibration |

### 3.2 Simulation Parameters

| Parameter | Value |
|---|---|
| N agents per country | 5,000 |
| T periods | 200 |
| Burn-in periods | 200 |
| Shock period | 100 |
| Monte Carlo runs | 100 |
| Random seed | 42 |

### 3.3 Shock Specifications

| Shock | Magnitude | Mechanism |
|---|---|---|
| Domestic monetary shock | +200 bps | Persistent additive shock to Taylor rule (AR(1), ρ = 0.95) |
| Foreign interest rate shock | +150 bps | Persistent shock to foreign central bank rate |

### 3.4 Scenarios

| # | Scenario | CBDC | Remunerated | i_c | Foreign Access |
|---|---|---|---|---|---|
| 1 | `no_cbdc` | No | — | 0 | — |
| 2 | `non_remunerated_cbdc` | Yes | No | 0 | No |
| 3 | `remunerated_cbdc` | Yes | Yes | 2% | No |
| 4 | `cbdc_foreign_access` | Yes | Yes | 2% | Full |
| 5 | `cbdc_foreign_restricted` | Yes | Yes | 2% | Partial (30%) |
| 6 | `domestic_monetary_shock` | Yes | Yes | 2% | No |
| 7 | `foreign_interest_rate_shock` | Yes | Yes | 2% | No |

---

## 4. Agent Definitions

### 4.1 Households

- **Population**: N = 5,000 per country (vectorized arrays)
- **State variables**: wealth, deposits, CBDC holdings, domestic bonds, foreign bonds, cash, consumption, labor supply
- **Heterogeneity**: Initial wealth drawn from N(μ, 0.05μ), clipped to [0.8μ, 1.2μ]
- **Decision**: Consumption-saving choice (Euler equation) and portfolio allocation (mean-variance optimization)

### 4.2 Firms

- **Type**: Representative firm per country
- **State variables**: capital, labor, output, wage, exports, imports, trade balance, price level
- **Technology**: Cobb-Douglas with TFP asymmetry (A_H = 1.0, A_F = 0.95)
- **Trade**: Export and import functions depend on exchange rate with elasticity η

### 4.3 Commercial Banks

- **Type**: Aggregate banking sector per country
- **Balance sheet**: Deposits → Reserves + Loans; shortfall covered by CB borrowing
- **Competition**: Deposit rate adjusts to compete with CBDC (Brunnermeier-Niepelt mechanism)
- **Lending**: L_t = κ × (D_t − Reserves)

### 4.4 Central Bank

- **Instruments**: Policy rate (Taylor rule), CBDC rate, foreign access restriction
- **Taylor rule**: i_t = ī + φ_π(π − π*) + φ_y(ŷ) + shock_t
- **Shock persistence**: rate_shock *= 0.95 each period (AR(1) decay)
- **CBDC supply**: Demand-determined (endogenous)
- **Foreign reserves**: Absorb net capital outflows

### 4.5 Foreign Agents

The Foreign country mirrors the Home country with:
- Slightly lower TFP (A_F = 0.95)
- Exogenous policy rate (i* = 3%)
- Symmetric agent structure (households, firms, banks, central bank)
- When CBDC foreign access is enabled, Foreign households can hold Home CBDC (scaled by restriction parameter)

---

## 5. Agent Behaviors and Connections

### 5.1 Interaction Topology

```
┌─────────────────────────────────────────────────────────┐
│                    HOME COUNTRY                         │
│                                                         │
│  Households ←──wage, output──→ Firms                   │
│      │                           │                      │
│      │ deposits                  │ loans                │
│      ↓                           ↓                      │
│  Commercial Banks ←──policy rate──→ Central Bank        │
│      │                               │                  │
│      │ CBDC competition              │ CBDC supply      │
│      └───────────────────────────────┘                  │
└────────────────────┬────────────────────────────────────┘
                     │ exchange rate, trade, capital flows
┌────────────────────┴────────────────────────────────────┐
│                   FOREIGN COUNTRY                       │
│          (symmetric structure)                          │
└─────────────────────────────────────────────────────────┘
```

### 5.2 Sequencing Within Each Period

1. **Firms** produce output, compute wages, update trade flows
2. **Households** observe wages/output, make consumption-saving decisions, allocate portfolio
3. **Commercial Banks** observe aggregate deposits/CBDC, adjust deposit rates, update loans
4. **Exchange Rate** updates based on net capital outflows (Dornbusch dynamics)
5. **Central Bank** observes inflation and output gap, sets policy rate via Taylor rule
6. **Households** update wealth based on portfolio returns

### 5.3 Cross-Country Linkages

- **Trade flows**: Home exports = f(E^η, Y_H); Home imports = f(Y_F / E^η)
- **Capital flows**: Dollarization drives net capital outflows
- **Exchange rate**: E_{t+1} = E_t + η_er × NCO + ε_t, bounded [0.3, 2.5]
- **CBDC foreign access**: Foreign households hold Home CBDC scaled by restriction parameter

---

## 6. Utility Function and Budget Constraint

### 6.1 Utility Function (Sidrauski, 1967)

Households maximize discounted lifetime utility:

$$\max \sum_{t=0}^{\infty} \beta^t \left[ \frac{C_{i,t}^{1-\sigma}}{1-\sigma} + \theta \ln(L_{i,t}) \right]$$

where:
- $C_{i,t}$ is consumption of household $i$ at time $t$
- $\sigma$ is the CRRA coefficient (risk aversion)
- $\theta$ is the liquidity preference weight
- $L_{i,t}$ is the liquidity aggregator

**Liquidity Aggregator:**

$$L_{i,t} = \alpha_d D_{i,t} + \alpha_c \text{CBDC}_{i,t} + \alpha_m M_{i,t}$$

where $D$ = deposits, $M$ = cash, and $\alpha_d + \alpha_c + \alpha_m = 1$.

> This specification follows Sidrauski (1967), who established the canonical money-in-utility framework showing that real money balances enter the utility function directly because they provide liquidity services. The extension to multiple liquid assets (deposits, CBDC, cash) with differentiated weights reflects their heterogeneous liquidity characteristics (Brunnermeier & Niepelt, 2019).

### 6.2 Budget Constraint

The intertemporal budget constraint for household $i$ is:

$$W_{i,t+1} = (1 + r_t^w) W_{i,t} + Y_{i,t} - C_{i,t} - T_{i,t}$$

where $r_t^w$ is the portfolio-weighted return:

$$r_t^w = s_d \cdot i_d + s_c \cdot i_c + s_f \cdot (i^* + \Delta E/E) + s_b \cdot i_\text{policy} + s_m \cdot 0$$

and $s_j$ denotes the portfolio share of asset $j$.

> This follows Obstfeld & Rogoff (1996, Ch. 10), extending the small-open-economy household problem to include CBDC as a distinct asset class. The wealth accumulation equation ensures flow consistency: next-period wealth equals current wealth compounded at the portfolio return, plus labor income, minus consumption and taxes.

### 6.3 Consumption Decision (Euler Equation)

Optimal consumption follows from the Euler equation:

$$C_{i,t}^{-\sigma} = \beta (1 + r_{t+1}^w) C_{i,t+1}^{-\sigma}$$

Implemented as a savings rate:

$$\text{savings\_rate} = 1 - \frac{1}{\beta (1 + r_t^w)}$$

### 6.4 Portfolio Allocation (Mean-Variance)

Portfolio shares are determined by mean-variance optimization over five assets:

$$s_j = \frac{\max(0, \; \bar{r}_j)}{\sum_k \max(0, \; \bar{r}_k)}$$

where $\bar{r}_j$ is the risk-adjusted expected return of asset $j$.

**Dollarization index** (Ize & Levy-Yeyati, 2003):

$$\omega_{i,t} = \frac{F_{i,t}}{W_{i,t}} = \frac{i^* + E[\Delta E/E] - i_\text{dom}}{\gamma \sigma_E^2}$$

> This captures the minimum-variance portfolio share of foreign-currency assets under inflation-rate uncertainty. CBDC introduction raises the effective domestic return, reducing $\omega$ and hence dollarization.

---

## 7. Arbitrage Condition: UIP with CBDC

### 7.1 Baseline UIP (without CBDC)

The standard uncovered interest parity condition:

$$i_t = i_t^* + E_t\left[\frac{\Delta E_{t+1}}{E_t}\right] + \rho_t$$

where $\rho_t$ is the country risk premium.

### 7.2 Modified UIP (with CBDC)

When CBDC is introduced, the effective domestic return becomes the maximum of the deposit rate and CBDC rate:

$$\max(i_t^d, \; i_t^c) = i_t^* + E_t\left[\frac{\Delta E_{t+1}}{E_t}\right] + \rho_t$$

### 7.3 Foreign CBDC Access Condition

When foreign agents can hold domestic CBDC, an additional arbitrage condition applies:

$$i_t^c - i_t^* = E_t\left[\frac{\Delta E_{t+1}}{E_t}\right] + \rho_\text{global}$$

> The modified UIP conditions represent the key theoretical contribution. CBDC remuneration introduces a new interest-rate floor for domestic assets, which alters the arbitrage relationship between domestic and foreign returns. The model tests whether this modified UIP is more closely satisfied than the baseline (Brunnermeier & Niepelt, 2019).

### 7.4 UIP Deviation Measurement

$$\text{dev}_t^{\text{baseline}} = i_t - i_t^* - E_t[\Delta E/E] - \rho_t$$

$$\text{dev}_t^{\text{modified}} = \max(i_t^d, i_t^c) - i_t^* - E_t[\Delta E/E] - \rho_t$$

A reduction in $|\text{dev}^{\text{modified}}|$ relative to $|\text{dev}^{\text{baseline}}|$ indicates improved international financial market efficiency.

---

## 8. Outputs: Generation and Storage

### 8.1 Output Folder

All outputs are saved to a **timestamped folder**:

```
results_YYYY-MM-DD_HHMM/
├── macro_variables.csv
├── portfolio_shares.csv
├── trade_flows.csv
├── welfare_metrics.csv
├── fig1_irf_domestic_monetary_shock.png
├── fig2_irf_foreign_interest_rate_shock.png
├── fig3_trade_flows.png
├── fig4_portfolio_dollarization.png
├── fig5_welfare_comparison.png
├── fig6_all_scenario_overlay.png
├── findings.txt
└── documentation.md
```

### 8.2 CSV File Descriptions

| File | Content | Rows | Key Columns |
|---|---|---|---|
| `macro_variables.csv` | Time-series macro data | 7 scenarios × T periods | scenario, period, home_output_{mean,p5,p95}, exchange_rate, interest rates, UIP deviations |
| `portfolio_shares.csv` | Portfolio allocation data | 7 scenarios × T periods | scenario, period, deposit_share, cbdc_share, foreign_share, cash_share, dollarization |
| `trade_flows.csv` | Trade flow data | 7 scenarios × T periods | scenario, period, exports, imports, trade_balance |
| `welfare_metrics.csv` | Cross-scenario welfare | 7 rows (1/scenario) | scenario, home_welfare, foreign_welfare, welfare_change_pct, SS reference values |

Each time-series variable includes three statistics from Monte Carlo averaging:
- `_mean`: point estimate (mean across MC runs)
- `_p5`: 5th percentile (lower confidence bound)
- `_p95`: 95th percentile (upper confidence bound)

### 8.3 Figures

| Figure | Content | Source |
|---|---|---|
| Fig 1 | 4×4 IRF grid: domestic monetary shock, "Full model" vs "Cash only" | macro_variables.csv, portfolio_shares.csv |
| Fig 2 | 4×4 IRF grid: foreign interest rate shock | macro_variables.csv, portfolio_shares.csv |
| Fig 3 | 2×2 trade flow comparison across 5 CBDC designs | trade_flows.csv |
| Fig 4 | 3×2 portfolio composition & dollarization dynamics | portfolio_shares.csv, macro_variables.csv |
| Fig 5 | Welfare bar chart (Home & Foreign) with MC error bars | welfare_metrics.csv |
| Fig 6 | 4×2 all-scenario macro overlay | macro_variables.csv |

All figures are generated from the CSV files (not from in-memory data), enabling post-hoc re-plotting.

### 8.4 Findings

`findings.txt` provides a structured academic summary covering:
- Executive summary
- CBDC vs cash-only comparison
- Exchange rate dynamics
- Dollarization effects
- Portfolio allocation shifts
- Trade flow impacts
- Welfare outcomes
- Modified UIP arbitrage test
- Monetary autonomy
- Policy implications

---

## 9. References

- Brunnermeier, M. K., & Niepelt, D. (2019). On the equivalence of private and public money. *Journal of Monetary Economics*, 106, 27–41.
- Calvo, G. A., & Végh, C. A. (1992). Currency substitution in developing countries: An introduction. *Revista de Análisis Económico*, 7(1), 3–27.
- Diamond, D. W., & Dybvig, P. H. (1983). Bank runs, deposit insurance, and liquidity. *Journal of Political Economy*, 91(3), 401–419.
- Dornbusch, R. (1976). Expectations and exchange rate dynamics. *Journal of Political Economy*, 84(6), 1161–1176.
- Ize, A., & Levy-Yeyati, E. (2003). Financial dollarization. *Journal of International Economics*, 59(2), 323–347.
- Obstfeld, M., & Rogoff, K. (1996). *Foundations of International Macroeconomics*. MIT Press.
- Sidrauski, M. (1967). Rational choice and patterns of growth in a monetary economy. *American Economic Review*, 57(2), 534–544.
