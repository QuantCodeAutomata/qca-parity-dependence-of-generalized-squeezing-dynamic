"""
Experiment 3 – Smallest Positive Eigenvalue Convergence and Asymptotic Spectrum (Figs 4 & 5).

For n ∈ {1,2,3,4} and even N from 1000 to 10000:
  - Compute the 10 smallest positive eigenvalues.
  - Determine if they converge (n=3,4) or vanish (n=1,2).
  - Fit E_min(N) = E₀ + C·N^{-β} to extract asymptotic value E₀.

Expected:
  n=1: E₀ → 0,  slope ≈ -0.51
  n=2: E₀ → 0,  slope ≈ -1.01
  n=3: E₀ ≈ 1.764
  n=4: E₀ ≈ 4.281615
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.spectral import (
    compute_eigenvalues,
    get_positive_eigenvalues,
    fit_asymptotic_value,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_ORDERS = [1, 2, 3, 4]

EVEN_N_LIST = [1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]
K_SMALLEST  = 10

PREDICTED_E0 = {3: 1.764, 4: 4.281615}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def run_experiment_3() -> dict:
    """Compute 10 smallest positive eigenvalues vs N for each n."""
    results: dict = {}

    for n in N_ORDERS:
        results[n] = {}
        print(f"\n--- n = {n} ---")
        for N in EVEN_N_LIST:
            assert N % 2 == 0, f"N={N} is not even!"
            eigs = compute_eigenvalues(n, N)
            pos  = get_positive_eigenvalues(eigs)
            assert len(pos) == N // 2, f"n={n}, N={N}: expected {N//2} positive eigenvalues"
            k_small = pos[:K_SMALLEST]
            results[n][N] = k_small
            print(f"  N={N:6d}: E_min = {k_small[0]:.6f}")

    return results


# ---------------------------------------------------------------------------
# Asymptotic fitting
# ---------------------------------------------------------------------------

def fit_asymptotic(results: dict) -> dict:
    fits: dict = {}
    for n in N_ORDERS:
        N_arr   = np.array(EVEN_N_LIST, dtype=float)
        E_mins  = np.array([results[n][N][0] for N in EVEN_N_LIST])
        fit     = fit_asymptotic_value(N_arr, E_mins)
        fits[n] = fit

        pred_E0 = PREDICTED_E0.get(n, 0.0)
        print(
            f"n={n}: E₀_fit={fit['E0']:.5f}  E₀_pred={pred_E0:.5f}  "
            f"β={fit['beta']:.3f}  R²={fit['r_squared']:.5f}  method={fit['method']}"
        )

    return fits


# ---------------------------------------------------------------------------
# Plotting (Fig 4 and Fig 5 style)
# ---------------------------------------------------------------------------

def plot_fig4(results: dict) -> None:
    """Plot 10 smallest positive eigenvalues vs N (semi-log x-axis)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    cmap   = plt.cm.viridis
    colors = [cmap(k / (K_SMALLEST - 1)) for k in range(K_SMALLEST)]
    N_arr  = np.array(EVEN_N_LIST)

    for idx, n in enumerate(N_ORDERS):
        ax = axes[idx]
        for k in range(K_SMALLEST):
            E_k = np.array([results[n][N][k] for N in EVEN_N_LIST])
            ax.semilogx(N_arr, E_k, "o-", color=colors[k],
                        linewidth=1.2, markersize=4,
                        label=f"j={k}" if idx == 0 else "_nolegend_")
        ax.set_title(f"n = {n}", fontsize=13)
        ax.set_xlabel("N", fontsize=11)
        ax.set_ylabel("Eigenvalue", fontsize=11)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Exp 3 – Fig 4: 10 Smallest Positive Eigenvalues vs N", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp3_fig4_eigenvalue_convergence.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Figure saved: {out_path}")


def plot_fig5(results: dict, fits: dict) -> None:
    """Plot smallest positive eigenvalue vs N with asymptotic fit inset."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    N_arr = np.array(EVEN_N_LIST, dtype=float)

    for idx, n in enumerate(N_ORDERS):
        ax  = axes[idx]
        E_m = np.array([results[n][N][0] for N in EVEN_N_LIST])
        fit = fits[n]
        E0  = fit["E0"]
        beta = fit["beta"]
        C    = fit["C"]

        ax.semilogx(N_arr, E_m, "bo-", linewidth=1.5, markersize=5, label="E_min(N)")

        # Fitted curve
        N_fine = np.logspace(np.log10(N_arr.min()), np.log10(N_arr.max()), 200)
        E_fit  = E0 + C * N_fine ** (-beta)
        ax.semilogx(N_fine, E_fit, "r--", linewidth=1.5,
                    label=rf"$E_0$={E0:.4f}, $\beta$={beta:.3f}")
        ax.axhline(E0, color="k", linestyle=":", linewidth=1, label=f"$E_0$={E0:.4f}")

        ax.set_title(f"n = {n}", fontsize=13)
        ax.set_xlabel("N", fontsize=11)
        ax.set_ylabel(r"$E_{\rm min}(N)$", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Log-log inset of (E_min - E0) vs N (only meaningful if E0 > 0)
        if E0 > 1e-6:
            residuals = E_m - E0
            pos_mask  = residuals > 0
            if pos_mask.sum() >= 3:
                inset = ax.inset_axes([0.55, 0.55, 0.4, 0.35])
                inset.loglog(N_arr[pos_mask], residuals[pos_mask],
                             "bo", markersize=4, label="E_min−E₀")
                inset.loglog(
                    N_arr[pos_mask],
                    C * N_arr[pos_mask] ** (-beta),
                    "r--", linewidth=1.2,
                )
                inset.set_xlabel("N", fontsize=7)
                inset.set_ylabel("E−E₀", fontsize=7)
                inset.tick_params(labelsize=6)
                inset.grid(True, alpha=0.3)

    fig.suptitle("Exp 3 – Fig 5: Smallest Positive Eigenvalue Convergence", fontsize=13)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp3_fig5_e0_convergence.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Figure saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_experiment_3()
    print("\n=== Asymptotic Fitting ===")
    fits = fit_asymptotic(results)
    plot_fig4(results)
    plot_fig5(results, fits)

    print("\n=== Exp 3 Summary ===")
    for n in N_ORDERS:
        f = fits[n]
        pred = PREDICTED_E0.get(n, 0.0)
        print(
            f"n={n}: E₀_fit={f['E0']:.5f}  E₀_pred={pred:.5f}  "
            f"β={f['beta']:.3f}  R²={f['r_squared']:.5f}"
        )
