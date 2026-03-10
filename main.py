"""
Main Entry Point
==================

Two-Country Open-Economy Agent-Based Model
for CBDC Macroeconomic Impact Analysis

Theoretical Framework:
    - Sidrauski (1967): Money-in-utility
    - Obstfeld & Rogoff (1996): Two-country open economy
    - Calvo & Végh (1992): Currency substitution
    - Ize & Levy-Yeyati (2003): Financial dollarization
    - Dornbusch (1976): Exchange rate overshooting
    - Brunnermeier & Niepelt (2019): CBDC and banking

Usage:
    python main.py

Output (all saved to timestamped folder results_YYYY-MM-DD_HHMM/):
    - CSV files: macro_variables.csv, portfolio_shares.csv,
                 trade_flows.csv, welfare_metrics.csv
    - Figures:   fig1-fig6 (publication-quality PNG, 300 DPI)
    - findings.txt: academic summary of results
    - documentation.md: full model documentation
"""

import sys
import os
import time
import shutil
import numpy as np
from datetime import datetime

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import CalibrationParams, Scenario, print_calibration_table
from simulation import Simulation
from export_csv import CSVExporter
from csv_figures import generate_figures_from_csv
from findings import generate_findings


def _create_output_dir() -> str:
    """Create a timestamped output directory under the project root."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    folder = os.path.join(PROJECT_ROOT, f"results_{stamp}")
    os.makedirs(folder, exist_ok=True)
    return folder


def main():
    """Run the full CBDC ABM analysis."""

    print("╔" + "═" * 68 + "╗")
    print("║  TWO-COUNTRY OPEN-ECONOMY CBDC AGENT-BASED MODEL                 ║")
    print("║  Macroeconomic Impact Analysis                                    ║")
    print("║                                                                   ║")
    print("║  Theoretical basis:                                               ║")
    print("║    Sidrauski (1967), Obstfeld-Rogoff (1996), Calvo-Végh (1992)    ║")
    print("║    Ize-Levy-Yeyati (2003), Dornbusch (1976),                      ║")
    print("║    Brunnermeier-Niepelt (2019)                                    ║")
    print("╚" + "═" * 68 + "╝")
    print()

    # ── Output directory ──
    output_dir = _create_output_dir()
    print(f"[Output] All results → {output_dir}")
    print()

    # ── Configuration ──
    cfg = CalibrationParams()

    print("[Config] Simulation parameters:")
    print(f"  N_agents      = {cfg.N_agents:,}")
    print(f"  T_periods     = {cfg.T_periods}")
    print(f"  T_burn        = {cfg.T_burn}")
    print(f"  n_monte_carlo = {cfg.n_monte_carlo}")
    print(f"  shock_period  = {cfg.shock_period}")
    print(f"  seed          = {cfg.seed}")
    print()

    # ── Calibration table ──
    print(print_calibration_table(cfg))
    print()

    # ── Scenarios ──
    print("Scenarios to evaluate:")
    for i, s in enumerate(Scenario.ALL, 1):
        print(f"  {i}. {s}")
    print()

    # ═══════════════════════════════════════════════════════
    # PHASE 1: Monte Carlo Simulation (~10 minutes)
    # ═══════════════════════════════════════════════════════
    print("=" * 70)
    print("PHASE 1: MONTE CARLO SIMULATION ENGINE")
    print(f"  {len(Scenario.ALL)} scenarios × {cfg.n_monte_carlo} MC runs "
          f"× {cfg.N_agents:,} agents × {cfg.T_periods} periods")
    print("=" * 70)

    t_start = time.time()

    sim = Simulation(cfg)
    results = sim.run_all_scenarios()

    t_sim = time.time() - t_start
    print(f"\n[Timing] Simulation time: {t_sim:.1f} seconds  "
          f"({t_sim / 60:.1f} minutes)")

    # ═══════════════════════════════════════════════════════
    # PHASE 2: CSV Export
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 2: CSV DATA EXPORT")
    print("=" * 70)

    exporter = CSVExporter(
        results=sim.results,
        welfare_results=sim.welfare_results,
        steady_states=sim.steady_states,
        cfg=cfg,
        output_dir=output_dir,
    )
    csv_paths = exporter.export_all()
    print(f"\n[Export] {len(csv_paths)} CSV files saved to {output_dir}")

    # ═══════════════════════════════════════════════════════
    # PHASE 3: Figures from CSV
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 3: FIGURE GENERATION (from CSV)")
    print("=" * 70)

    fig_paths = generate_figures_from_csv(
        output_dir=output_dir,
        shock_period=cfg.shock_period,
    )
    print(f"[Figures] {len(fig_paths)} figures generated from CSV data")

    # Also generate the original 8-panel IRF plot
    original_plot_path = os.path.join(output_dir, 'scientific_cbdc_irf_results.png')
    sim.generate_output(save_path=original_plot_path)

    # ═══════════════════════════════════════════════════════
    # PHASE 4: Findings & Documentation
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("PHASE 4: FINDINGS & DOCUMENTATION")
    print("=" * 70)

    findings_path = generate_findings(
        output_dir=output_dir,
        shock_period=cfg.shock_period,
    )
    print(f"[Findings]  {os.path.basename(findings_path)}")

    # Copy documentation.md into the output folder
    doc_src = os.path.join(PROJECT_ROOT, "documentation.md")
    doc_dst = os.path.join(output_dir, "documentation.md")
    if os.path.exists(doc_src):
        shutil.copy2(doc_src, doc_dst)
        print(f"[Docs]      documentation.md")
    else:
        print("[Docs]      documentation.md not found in project root – skipped")

    # ═══════════════════════════════════════════════════════
    # PHASE 5: Identification Strategy Results
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("IDENTIFICATION STRATEGY RESULTS")
    print("=" * 70)

    # 1. Exchange rate response comparison
    print("\n1. EXCHANGE RATE RESPONSE TO MONETARY SHOCK (with vs without CBDC):")
    for scen in [Scenario.NO_CBDC, Scenario.REMUNERATED_CBDC,
                 Scenario.DOMESTIC_MONETARY_SHOCK]:
        if scen in results and 'exchange_rate' in results[scen]:
            er = results[scen]['exchange_rate']['mean']
            pre = np.mean(er[max(0, cfg.shock_period - 5):cfg.shock_period])
            post = np.mean(er[cfg.shock_period:min(cfg.shock_period + 10, len(er))])
            change = (post - pre) / max(abs(pre), 1e-10) * 100
            print(f"  {scen:<40}: ΔE/E = {change:+.3f}%")

    # 2. Dollarization response
    print("\n2. DOLLARIZATION RESPONSE:")
    for scen in [Scenario.NO_CBDC, Scenario.REMUNERATED_CBDC,
                 Scenario.CBDC_FOREIGN_ACCESS]:
        if scen in results and 'home_dollarization' in results[scen]:
            dol = results[scen]['home_dollarization']['mean']
            early = np.mean(dol[:20])
            late = np.mean(dol[-20:])
            print(f"  {scen:<40}: ω_early={early:.4f}, ω_late={late:.4f}")

    # 3. UIP deviation
    print("\n3. UIP DEVIATION (modified vs baseline):")
    for scen in [Scenario.NO_CBDC, Scenario.REMUNERATED_CBDC]:
        if scen in results and 'uip_modified' in results[scen]:
            uip = results[scen]['uip_modified']['mean']
            mean_dev = np.mean(np.abs(uip))
            print(f"  {scen:<40}: mean |UIP dev| = {mean_dev:.6f}")

    # 4. Monetary autonomy
    print("\n4. MONETARY AUTONOMY INDEX:")
    for scen in Scenario.ALL:
        if scen in results and 'monetary_autonomy' in results[scen]:
            aut = results[scen]['monetary_autonomy']['mean']
            mean_aut = np.mean(aut)
            print(f"  {scen:<40}: mean autonomy = {mean_aut:.6f}")

    # 5. Welfare
    print("\n5. WELFARE CHANGE (% relative to no-CBDC baseline):")
    baseline_w = sim.welfare_results.get(Scenario.NO_CBDC, {}).get('home', 0)
    for scen in Scenario.ALL:
        if scen in sim.welfare_results:
            w = sim.welfare_results[scen]['home']
            dw = (w - baseline_w) / max(abs(baseline_w), 1e-10) * 100
            print(f"  {scen:<40}: ΔW = {dw:+.4f}%")

    # ── Modified UIP arbitrage condition ──
    print("\n" + "=" * 70)
    print("MODIFIED UIP ARBITRAGE CONDITION TEST")
    print("=" * 70)
    print("""
    Baseline UIP:    i_t = i_t* + E[ΔE/E] + ρ_t
    Modified UIP:    max(i_d, i_c) = i_t* + E[ΔE/E] + ρ_t
    Foreign CBDC:    i_c - i_t* = E[ΔE/E] + ρ_global

    The model tests whether CBDC remuneration introduces a new
    arbitrage condition linking domestic rates, exchange rates,
    foreign rates, and CBDC remuneration.
    """)

    for scen in [Scenario.NO_CBDC, Scenario.REMUNERATED_CBDC,
                 Scenario.CBDC_FOREIGN_ACCESS]:
        if scen in results:
            data = results[scen]
            if all(v in data for v in ['i_dom_effective', 'uip_baseline', 'uip_modified']):
                i_eff = np.mean(data['i_dom_effective']['mean'])
                uip_b = np.mean(np.abs(data['uip_baseline']['mean']))
                uip_m = np.mean(np.abs(data['uip_modified']['mean']))
                print(f"  {scen}:")
                print(f"    Effective domestic rate  = {i_eff:.6f}")
                print(f"    Baseline UIP deviation   = {uip_b:.6f}")
                print(f"    Modified UIP deviation   = {uip_m:.6f}")
                print()

    # ═══════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════
    t_total = time.time() - t_start

    all_output_files = (
        csv_paths
        + fig_paths
        + [original_plot_path, findings_path]
        + ([doc_dst] if os.path.exists(doc_dst) else [])
    )

    print("=" * 70)
    print("RUN SUMMARY")
    print("=" * 70)
    print(f"  Simulation time     : {t_sim:.1f}s ({t_sim/60:.1f} min)")
    print(f"  Total time          : {t_total:.1f}s ({t_total/60:.1f} min)")
    print(f"  Output directory    : {output_dir}")
    print(f"  Total output files  : {len(all_output_files)}")
    print()
    print("  Contents:")
    for p in sorted(all_output_files):
        print(f"    - {os.path.basename(p)}")
    print("=" * 70)
    print("Simulation complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
