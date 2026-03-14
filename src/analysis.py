"""
Analysis Module — Orchestrates Experiments and Generates Figures

Runs analytical and Monte Carlo experiments across all topologies,
performs sensitivity analysis, and produces publication-quality figures.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['mathtext.fontset'] = 'cm'

from src.ctmc_model import NetworkReliabilityCTMC
from src.simulation import monte_carlo_availability
from src.topologies import build_topologies, draw_topologies


# ======================================================================
# Configuration
# ======================================================================
RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'results'))
N_NODES = 6
FAIL_RATE = 0.05      # λ
RECOVER_RATE = 0.10   # μ
SIM_TIME = 5000.0
NUM_RUNS = 50
RECORD_INTERVAL = 10.0


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ======================================================================
# Core experiment
# ======================================================================
def run_topology_comparison():
    """
    For each topology: solve steady-state analytically, run Monte Carlo,
    and collect results for plotting.

    Returns
    -------
    results : dict  { name: { 'analytical', 'mc_mean', 'ci_low', 'ci_high',
                               'avg_times', 'avg_avail' } }
    """
    topologies = build_topologies(n=N_NODES)
    results = {}

    for name, graph in topologies.items():
        print(f"\n{'='*60}")
        print(f"  Topology: {name}  (|V|={graph.number_of_nodes()}, "
              f"|E|={graph.number_of_edges()})")
        print(f"{'='*60}")

        model = NetworkReliabilityCTMC(graph, FAIL_RATE, RECOVER_RATE)

        # ---- Analytical steady-state ----
        pi, analytical = model.solve_steady_state()
        print(f"  Analytical availability : {analytical:.6f}")
        print(f"  State-space size        : {model.num_states}")
        print(f"  Functional states       : {len(model.get_functional_states())}")

        # ---- Monte Carlo ----
        print(f"  Running {NUM_RUNS} MC replications (T={SIM_TIME}) ...")
        mc = monte_carlo_availability(model, num_runs=NUM_RUNS,
                                      max_time=SIM_TIME,
                                      record_interval=RECORD_INTERVAL)
        print(f"  MC mean availability    : {mc['mean_avail']:.6f}")
        print(f"  MC 95% CI              : [{mc['ci_low']:.6f}, {mc['ci_high']:.6f}]")
        print(f"  MC std dev              : {mc['std']:.6f}")

        results[name] = {
            'analytical': analytical,
            'mc_mean': mc['mean_avail'],
            'ci_low': mc['ci_low'],
            'ci_high': mc['ci_high'],
            'avg_times': mc['avg_times'],
            'avg_avail': mc['avg_avail'],
        }

    return results


# ======================================================================
# Sensitivity analysis  (sweep λ/μ ratio)
# ======================================================================
def run_sensitivity_analysis(ratios=None):
    """
    Sweep the failure-to-repair ratio ρ = λ/μ while keeping μ fixed.

    Returns
    -------
    sens : dict  { name: { 'ratios': [...], 'availabilities': [...] } }
    """
    if ratios is None:
        ratios = np.linspace(0.1, 1.5, 15)

    topologies = build_topologies(n=N_NODES)
    sens = {}

    for name, graph in topologies.items():
        avails = []
        for rho in ratios:
            lam = rho * RECOVER_RATE  # λ = ρ · μ
            model = NetworkReliabilityCTMC(graph, lam, RECOVER_RATE)
            _, a = model.solve_steady_state()
            avails.append(a)
        sens[name] = {'ratios': ratios, 'availabilities': avails}
        print(f"  Sensitivity sweep done for {name}")

    return sens


# ======================================================================
# Figure generators
# ======================================================================
COLORS = {'Path': '#E53935', 'Complete (Mesh)': '#1E88E5',
           'Scale-Free (BA)': '#43A047'}


def plot_convergence(results: dict, savepath: str):
    """MC running availability vs time, with analytical reference lines."""
    fig, ax = plt.subplots(figsize=(10, 5.5))

    for name, r in results.items():
        c = COLORS[name]
        ax.plot(r['avg_times'], r['avg_avail'], color=c, linewidth=1.4,
                label=f'{name} (MC avg)', alpha=0.85)
        ax.axhline(y=r['analytical'], color=c, linestyle='--', linewidth=1.8,
                    label=f'{name} (analytical)', alpha=0.7)

    ax.set_xlabel('Simulation Time  $t$', fontsize=12)
    ax.set_ylabel('Running Availability  $\\hat{A}(t)$', fontsize=12)
    ax.set_title('Monte Carlo Convergence to Analytical Steady-State',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, ncol=2, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(savepath, dpi=200, bbox_inches='tight')
    print(f"[✓] Convergence plot saved → {savepath}")
    plt.close(fig)


def plot_availability_bar(results: dict, savepath: str):
    """Grouped bar chart: analytical vs MC availability per topology."""
    names = list(results.keys())
    analytical = [results[n]['analytical'] for n in names]
    mc_mean = [results[n]['mc_mean'] for n in names]
    mc_err = [(results[n]['mc_mean'] - results[n]['ci_low']) for n in names]

    x = np.arange(len(names))
    width = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, analytical, width, label='Analytical',
                   color='#1565C0', edgecolor='#0D47A1', linewidth=0.8)
    bars2 = ax.bar(x + width/2, mc_mean, width, yerr=mc_err,
                   label='Monte Carlo (95% CI)', color='#EF6C00',
                   edgecolor='#E65100', linewidth=0.8, capsize=4)

    ax.set_ylabel('Steady-State Availability', fontsize=12)
    ax.set_title('Analytical vs Simulated Availability by Topology',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.grid(axis='y', alpha=0.3)

    # Annotate bar values
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                f'{bar.get_height():.4f}', ha='center', fontsize=8.5,
                fontweight='bold', color='#1565C0')
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.025,
                f'{bar.get_height():.4f}', ha='center', fontsize=8.5,
                fontweight='bold', color='#EF6C00')

    fig.tight_layout()
    fig.savefig(savepath, dpi=200, bbox_inches='tight')
    print(f"[✓] Bar chart saved → {savepath}")
    plt.close(fig)


def plot_sensitivity(sens: dict, savepath: str):
    """Availability vs λ/μ ratio for each topology."""
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for name, s in sens.items():
        c = COLORS[name]
        ax.plot(s['ratios'], s['availabilities'], color=c, linewidth=2.2,
                marker='o', markersize=5, label=name)

    ax.set_xlabel(r'Failure-to-Repair Ratio  $\rho = \lambda / \mu$',
                  fontsize=12)
    ax.set_ylabel('Steady-State Availability', fontsize=12)
    ax.set_title(r'Sensitivity Analysis: Availability vs $\rho$',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.02, 1.05)
    fig.tight_layout()
    fig.savefig(savepath, dpi=200, bbox_inches='tight')
    print(f"[✓] Sensitivity plot saved → {savepath}")
    plt.close(fig)


# ======================================================================
# Print LaTeX-ready results table
# ======================================================================
def print_latex_table(results: dict):
    """Print a LaTeX tabular block with the main results."""
    print("\n% ---- LaTeX Table ----")
    print(r"\begin{tabular}{lccc}")
    print(r"\toprule")
    print(r"Topology & $A_{\text{analytical}}$ & "
          r"$\bar{A}_{\text{MC}}$ & 95\% CI \\")
    print(r"\midrule")
    for name, r in results.items():
        print(f"{name} & {r['analytical']:.4f} & {r['mc_mean']:.4f} & "
              f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


# ======================================================================
# Master runner
# ======================================================================
def run_all():
    """Execute the full analysis pipeline."""
    ensure_results_dir()
    topologies = build_topologies(n=N_NODES)

    # 1) Topology diagrams
    print("\n[1/4] Drawing topologies ...")
    draw_topologies(topologies,
                    savepath=os.path.join(RESULTS_DIR, 'topology_diagrams.png'))

    # 2) Main comparison experiment
    print("\n[2/4] Running topology comparison ...")
    results = run_topology_comparison()

    # 3) Generate figures
    print("\n[3/4] Generating figures ...")
    plot_convergence(results,
                     os.path.join(RESULTS_DIR, 'convergence_plot.png'))
    plot_availability_bar(results,
                          os.path.join(RESULTS_DIR, 'availability_comparison.png'))

    # 4) Sensitivity analysis
    print("\n[4/4] Running sensitivity analysis ...")
    sens = run_sensitivity_analysis()
    plot_sensitivity(sens,
                     os.path.join(RESULTS_DIR, 'sensitivity_analysis.png'))

    # Summary table (for LaTeX)
    print_latex_table(results)

    print("\n" + "="*60)
    print("  All analyses complete.  Figures saved to results/")
    print("="*60)

    return results, sens
