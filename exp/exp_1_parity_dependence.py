"""
Experiment 1 – Parity Dependence of Generalised Squeezing Dynamics (Fig. 1).

Simulates ⟨â†â⟩(r) for n ∈ {1,2,3,4,5,6} with N ∈ {1000, 1001, 10000, 10001},
K = 0 (no Kerr), r ∈ [0, 2], δr = 0.01.

Expected outcomes:
  n = 1, 2  : No parity dependence; all N curves agree.
  n = 3, 4  : Oscillation amplitude grows with N (no convergence).
  n = 5, 6  : Even-N curves converge to one limit; odd-N to another distinct limit.
              max⟨â†â⟩ ≈ 0.4 for n=5 (odd-N), ≈ 0.09 for n=6 (odd-N).
"""

from __future__ import annotations

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dynamics import simulate_dynamics

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_VALUES   = [1000, 1001, 2000, 2001]
N_ORDERS   = [1, 2, 3, 4, 5, 6]
R_MAX      = 2.0
N_STEPS    = 201          # 0.00, 0.01, …, 2.00

CURVE_STYLES = {
    1000:  {"color": "red",   "ls": "-",  "lw": 1.5, "label": "N=1000"},
    1001:  {"color": "green", "ls": "-",  "lw": 1.5, "label": "N=1001"},
    2000: {"color": "cyan",  "ls": "--", "lw": 1.5, "label": "N=2000"},
    2001: {"color": "blue",  "ls": "--", "lw": 1.5, "label": "N=2001"},
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_experiment_1() -> dict:
    """Run exp_1: parity-dependence dynamics for all n and N values.

    Returns
    -------
    results : dict
        results[n][N] = (r_values, avg_photon)
    """
    results: dict = {}

    for n in N_ORDERS:
        results[n] = {}
        print(f"\n--- n = {n} ---")
        for N in N_VALUES:
            t0 = time.time()
            r_vals, avg_n = simulate_dynamics(n, N, R_MAX, N_STEPS, K=0.0)
            dt = time.time() - t0

            # Validation
            assert abs(avg_n[0]) < 1e-10, f"n={n}, N={N}: ⟨n̂⟩(0) ≠ 0"

            results[n][N] = (r_vals, avg_n)
            max_n = float(np.max(avg_n))
            print(f"  N={N:6d}: max⟨n̂⟩ = {max_n:.4f}  ({dt:.1f}s)")

    return results


def plot_experiment_1(results: dict) -> None:
    """Create 6-panel figure (one per n) with four curves per panel."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, n in enumerate(N_ORDERS):
        ax = axes[idx]
        for N, style in CURVE_STYLES.items():
            r_vals, avg_n = results[n][N]
            ax.plot(r_vals, avg_n,
                    color=style["color"],
                    linestyle=style["ls"],
                    linewidth=style["lw"],
                    label=style["label"])
        ax.set_title(f"n = {n}", fontsize=13)
        ax.set_xlabel("r", fontsize=11)
        ax.set_ylabel(r"$\langle \hat{n} \rangle$", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 1 – Parity Dependence of Generalised Squeezing Dynamics\n"
        r"$\langle \hat{a}^\dagger \hat{a} \rangle(r)$ for K = 0, r $\in$ [0, 2]",
        fontsize=13,
    )
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "exp1_parity_dependence.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


def summarise_experiment_1(results: dict) -> dict:
    """Compute key metrics for RESULTS.md."""
    metrics: dict = {}
    for n in N_ORDERS:
        metrics[n] = {}
        for N in N_VALUES:
            _, avg_n = results[n][N]
            metrics[n][N] = {
                "max_avg_photon": float(np.max(avg_n)),
                "final_avg_photon": float(avg_n[-1]),
            }

    # Parity convergence check for n=5, n=6
    for n in [5, 6]:
        r1k, a1k   = results[n][1000]
        r10k, a10k = results[n][2000]
        r1k1, a1k1 = results[n][1001]
        r10k1, a10k1 = results[n][2001]

        diff_even = np.max(np.abs(a1k - a10k))
        diff_odd  = np.max(np.abs(a1k1 - a10k1))
        diff_par  = np.max(np.abs(a1k - a1k1))

        metrics[n]["diff_even_N"]    = float(diff_even)
        metrics[n]["diff_odd_N"]     = float(diff_odd)
        metrics[n]["parity_gap"]     = float(diff_par)

    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_experiment_1()
    plot_experiment_1(results)
    metrics = summarise_experiment_1(results)

    print("\n=== Exp 1 Summary ===")
    for n in N_ORDERS:
        print(f"n={n}:")
        for N in N_VALUES:
            m = metrics[n][N]
            print(f"  N={N:6d}: max⟨n̂⟩ = {m['max_avg_photon']:.4f}")
        if n in [5, 6]:
            print(f"  Parity gap (N=1000 vs N=1001) = {metrics[n]['parity_gap']:.4f}")
            print(f"  Even-N diff (1000 vs 2000)    = {metrics[n]['diff_even_N']:.4f}")
            print(f"  Odd-N  diff (1001 vs 2001)    = {metrics[n]['diff_odd_N']:.4f}")
