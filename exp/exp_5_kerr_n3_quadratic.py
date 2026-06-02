"""
Experiment 5 – Quadratic Kerr Regularisation of n=3 Squeezing Dynamics (Fig. 3).

Demonstrates that K·(3N)^{1/2} > 1 (quadratic Kerr dominance) eliminates even-odd
parity dependence.

n=3, h=2, K ∈ {1e-3, 1e-2, 1e-1, 1.0}, N ∈ {1000, 1001, 10000, 10001},
r ∈ [0, 4], δr = 0.01.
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
N_VAL = 3               # squeezing order
H_VAL = 2               # Kerr interaction order (quadratic)
K_VALUES  = [1e-3, 1e-2, 1e-1, 1.0]
N_VALUES  = [1000, 1001, 2000, 2001]
R_MAX     = 4.0
N_STEPS   = 401          # 0.00, 0.01, …, 4.00

CURVE_STYLES = {
    1000:  {"color": "red",   "ls": "-",  "lw": 1.5, "label": "N=1000"},
    1001:  {"color": "green", "ls": "-",  "lw": 1.5, "label": "N=1001"},
    2000: {"color": "cyan",  "ls": "--", "lw": 1.5, "label": "N=2000"},
    2001: {"color": "blue",  "ls": "--", "lw": 1.5, "label": "N=2001"},
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def dominance_ratio(K: float, n: int, N: int) -> float:
    """K · (n·N)^{1/2} — quadratic Kerr dominance condition."""
    return K * (n * N) ** 0.5


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_experiment_5() -> dict:
    """Simulate ⟨n̂⟩(r) for all (K, N) pairs."""
    results: dict = {}

    for K in K_VALUES:
        results[K] = {}
        print(f"\n--- K = {K:.0e} ---")
        for N in N_VALUES:
            dr = dominance_ratio(K, N_VAL, N)
            r_vals, avg_n = simulate_dynamics(N_VAL, N, R_MAX, N_STEPS, K=K, h=H_VAL)

            assert abs(avg_n[0]) < 1e-10
            results[K][N] = (r_vals, avg_n)
            print(
                f"  N={N:6d}: dominance={dr:.3f}  "
                f"{'KERR_DOM' if dr > 1 else 'SQ_DOM':9s}  "
                f"max⟨n̂⟩={np.max(avg_n):.4f}"
            )

    return results


# ---------------------------------------------------------------------------
# Convergence metrics
# ---------------------------------------------------------------------------

def compute_convergence_metrics(results: dict) -> dict:
    metrics: dict = {}
    for K in K_VALUES:
        _, a1k   = results[K][1000]
        _, a10k  = results[K][2000]
        _, a1k1  = results[K][1001]
        _, a10k1 = results[K][2001]

        parity_gap_small = float(np.max(np.abs(a1k  - a1k1)))
        parity_gap_large = float(np.max(np.abs(a10k - a10k1)))
        even_n_diff      = float(np.max(np.abs(a1k  - a10k)))
        odd_n_diff       = float(np.max(np.abs(a1k1 - a10k1)))

        metrics[K] = {
            "parity_gap_N1000":  parity_gap_small,
            "parity_gap_N2000": parity_gap_large,
            "even_N_diff":       even_n_diff,
            "odd_N_diff":        odd_n_diff,
        }
    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_5(results: dict, metrics: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for idx, K in enumerate(K_VALUES):
        ax = axes[idx]
        for N, style in CURVE_STYLES.items():
            r_vals, avg_n = results[K][N]
            ax.plot(r_vals, avg_n,
                    color=style["color"], ls=style["ls"],
                    lw=style["lw"], label=style["label"])

        dr = dominance_ratio(K, N_VAL, 1000)
        status = "KERR-DOM" if dr > 1 else "SQ-DOM"
        ax.set_title(
            f"K = {K:.0e}  |  K·√(3·1000) = {dr:.2f}  [{status}]",
            fontsize=11,
        )
        ax.set_xlabel("r", fontsize=11)
        ax.set_ylabel(r"$\langle \hat{n} \rangle$", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Annotate parity gap
        pg = metrics[K]["parity_gap_N1000"]
        ax.text(0.02, 0.97, f"parity gap (N=1000): {pg:.3f}",
                transform=ax.transAxes, fontsize=7,
                verticalalignment="top", color="purple")

    fig.suptitle(
        "Exp 5 – Quadratic Kerr Regularisation of n=3 Squeezing\n"
        r"$\langle\hat{n}\rangle(r)$ for n=3, h=2, r $\in$ [0,4]",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp5_kerr_n3_quadratic.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_experiment_5()
    metrics = compute_convergence_metrics(results)

    print("\n=== Exp 5 Summary ===")
    for K in K_VALUES:
        m = metrics[K]
        dr = dominance_ratio(K, N_VAL, 1000)
        print(
            f"K={K:.0e}  dom={dr:.3f}  "
            f"parity_gap(N=1000)={m['parity_gap_N1000']:.4f}  "
            f"parity_gap(N=2000)={m['parity_gap_N2000']:.4f}"
        )

    plot_experiment_5(results, metrics)
