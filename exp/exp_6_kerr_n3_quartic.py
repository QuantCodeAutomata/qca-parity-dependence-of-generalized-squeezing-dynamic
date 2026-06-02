"""
Experiment 6 – Quartic Kerr Regularisation of n=3 Squeezing Dynamics (Fig. 8).

K₄/4! · (â†)⁴â⁴ added to Ĥ₃ with dominance condition K₄·(3N)^{5/2}/4! > 1.

n=3, h=4, K₄ ∈ {1e-9, 1e-8, 1e-7, 1e-6}, N ∈ {1000, 1001, 10000, 10001},
r ∈ [0, 4], δr = 0.01.

Crossover for N=1000: K₄ ≈ 24/(3000)^{5/2} ≈ 4.9×10⁻⁸.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dynamics import simulate_dynamics

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_VAL    = 3
H_VAL    = 4                       # quartic Kerr
K4_VALUES = [1e-9, 1e-8, 1e-7, 1e-6]
N_VALUES  = [1000, 1001, 2000, 2001]
R_MAX     = 4.0
N_STEPS   = 401

CURVE_STYLES = {
    1000:  {"color": "red",   "ls": "-",  "lw": 1.5, "label": "N=1000"},
    1001:  {"color": "green", "ls": "-",  "lw": 1.5, "label": "N=1001"},
    2000: {"color": "cyan",  "ls": "--", "lw": 1.5, "label": "N=2000"},
    2001: {"color": "blue",  "ls": "--", "lw": 1.5, "label": "N=2001"},
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def dominance_quartic_n3(K4: float, N: int) -> float:
    """K₄ · (3N)^{5/2} / 24 — quartic Kerr dominance condition for n=3."""
    import math
    return K4 * (3.0 * N) ** 2.5 / math.factorial(4)


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_experiment_6() -> dict:
    results: dict = {}

    for K4 in K4_VALUES:
        results[K4] = {}
        print(f"\n--- K₄ = {K4:.0e} ---")
        for N in N_VALUES:
            dom = dominance_quartic_n3(K4, N)
            r_vals, avg_n = simulate_dynamics(N_VAL, N, R_MAX, N_STEPS, K=K4, h=H_VAL)

            assert abs(avg_n[0]) < 1e-10
            results[K4][N] = (r_vals, avg_n)
            print(
                f"  N={N:6d}: dom={dom:.3e}  "
                f"{'K4_DOM' if dom > 1 else 'SQ_DOM':8s}  "
                f"max⟨n̂⟩={np.max(avg_n):.4f}"
            )

    return results


def compute_metrics(results: dict) -> dict:
    metrics: dict = {}
    for K4 in K4_VALUES:
        _, a1k   = results[K4][1000]
        _, a10k  = results[K4][2000]
        _, a1k1  = results[K4][1001]
        _, a10k1 = results[K4][2001]

        metrics[K4] = {
            "parity_gap_N1000":  float(np.max(np.abs(a1k  - a1k1))),
            "parity_gap_N2000": float(np.max(np.abs(a10k - a10k1))),
            "even_N_diff":       float(np.max(np.abs(a1k  - a10k))),
            "odd_N_diff":        float(np.max(np.abs(a1k1 - a10k1))),
        }
    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_6(results: dict, metrics: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for idx, K4 in enumerate(K4_VALUES):
        ax = axes[idx]
        for N, style in CURVE_STYLES.items():
            r_vals, avg_n = results[K4][N]
            ax.plot(r_vals, avg_n,
                    color=style["color"], ls=style["ls"],
                    lw=style["lw"], label=style["label"])

        dom = dominance_quartic_n3(K4, 1000)
        status = "K4-DOM" if dom > 1 else "SQ-DOM"
        ax.set_title(
            f"K₄ = {K4:.0e}  |  dom(N=1000)={dom:.3f}  [{status}]",
            fontsize=10,
        )
        ax.set_xlabel("r", fontsize=11)
        ax.set_ylabel(r"$\langle \hat{n} \rangle$", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        pg = metrics[K4]["parity_gap_N1000"]
        ax.text(0.02, 0.97, f"parity gap (N=1000): {pg:.3f}",
                transform=ax.transAxes, fontsize=7,
                verticalalignment="top", color="purple")

    fig.suptitle(
        "Exp 6 – Quartic Kerr Regularisation of n=3 Squeezing\n"
        r"$\langle\hat{n}\rangle(r)$ for n=3, h=4, r $\in$ [0,4]",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp6_kerr_n3_quartic.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


if __name__ == "__main__":
    results = run_experiment_6()
    metrics = compute_metrics(results)

    print("\n=== Exp 6 Summary ===")
    for K4 in K4_VALUES:
        m = metrics[K4]
        dom = dominance_quartic_n3(K4, 1000)
        print(
            f"K₄={K4:.0e}  dom(N=1000)={dom:.4f}  "
            f"parity_gap(N=1000)={m['parity_gap_N1000']:.4f}  "
            f"parity_gap(N=2000)={m['parity_gap_N2000']:.4f}"
        )

    plot_experiment_6(results, metrics)
