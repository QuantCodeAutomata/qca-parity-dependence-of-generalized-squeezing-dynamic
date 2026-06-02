"""
Experiment 2 – Spectral Structure Near Zero Eigenvalue and Power-Law Scaling (Fig. 2).

Analyses the eigenvalue structure of Ĥ_n^(N) near the spectral centre for
n ∈ {1,2,3,4}, N ∈ {1000, 1001}.

Fits E_j = α·j^γ and compares γ against predicted values:
  n=1: γ ≈ 1.001
  n=2: γ ≈ 1.217
  n=3: γ ≈ 1.590
  n=4: γ ≈ 2.035
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow `python exp/exp_2_spectral_structure.py` from the repo root *or* from
# inside the exp/ directory without a package-install step.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.spectral import (
    compute_eigenvalues,
    get_positive_eigenvalues,
    fit_power_law_vs_index,
)
from src.hamiltonian import verify_spectrum_symmetry

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_ORDERS  = [1, 2, 3, 4]
N_VALUES  = [1000, 1001]
J_MAX_FIT = 20          # fit E_j for j = 1 … 20

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PREDICTED_GAMMA = {1: 1.001, 2: 1.217, 3: 1.590, 4: 2.035}


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def run_experiment_2() -> dict:
    """Compute eigenvalues and fit power laws for all (n, N) pairs."""
    results: dict = {}

    for n in N_ORDERS:
        results[n] = {}
        print(f"\n--- n = {n} ---")
        for N in N_VALUES:
            eigs = compute_eigenvalues(n, N)

            # Spectrum validation.
            # Numerical noise pushes the near-zero eigenvalue to O(1e-8) for
            # large n (e.g. n=4, N=1001 → min|λ|≈4e-8).  The next eigenvalue
            # is always ≥0.09, so a 1e-5 threshold cleanly separates the
            # algebraic zero from the rest of the spectrum for all n ∈ {1..4}.
            ZERO_TOL = 1e-5
            symm_ok = verify_spectrum_symmetry(eigs)
            n_zero  = int(np.sum(np.abs(eigs) < ZERO_TOL))
            if N % 2 == 1:  # odd N
                assert n_zero >= 1, (
                    f"n={n}, N={N}: expected ≥1 near-zero eigenvalue "
                    f"(got 0; min|λ|={np.min(np.abs(eigs)):.3e})"
                )
            else:           # even N
                assert n_zero == 0, (
                    f"n={n}, N={N}: expected 0 near-zero eigenvalues "
                    f"(got {n_zero}; min|λ|={np.min(np.abs(eigs)):.3e})"
                )

            pos_eigs = get_positive_eigenvalues(eigs)
            # For odd N include the zero at position 0
            if N % 2 == 1:
                nonneg_eigs = np.concatenate([[0.0], pos_eigs])
            else:
                nonneg_eigs = pos_eigs

            # Power-law fit on j = 1 … 20
            fit = fit_power_law_vs_index(nonneg_eigs, j_start=1, j_end=J_MAX_FIT)

            results[n][N] = {
                "eigenvalues":   eigs,
                "nonneg_eigs":   nonneg_eigs,
                "fit":           fit,
                "symm_ok":       symm_ok,
                "n_zero":        n_zero,
            }

            gamma_pred = PREDICTED_GAMMA[n]
            gamma_fit  = fit["gamma"]
            print(
                f"  N={N}: γ_fit={gamma_fit:.3f}  γ_pred={gamma_pred:.3f}  "
                f"R²={fit['r_squared']:.5f}  n_zero={n_zero}  symm={symm_ok}"
            )

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_2(results: dict) -> None:
    """Log-log plot of E_j vs j for j=0..20, with power-law fit overlay."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    markers_N = {1000: "o", 1001: "x"}
    colors_N  = {1000: "steelblue", 1001: "darkorange"}

    for idx, n in enumerate(N_ORDERS):
        ax = axes[idx]
        gamma_pred = PREDICTED_GAMMA[n]

        j_plot = np.arange(0, J_MAX_FIT + 1)
        j_fine = np.linspace(0.5, J_MAX_FIT, 200)

        for N in N_VALUES:
            nonneg = results[n][N]["nonneg_eigs"]
            E_plot = nonneg[:J_MAX_FIT + 1]
            valid  = E_plot > 0

            ax.semilogy(
                j_plot[valid], E_plot[valid],
                marker=markers_N[N],
                linestyle="none",
                color=colors_N[N],
                markersize=6,
                label=f"N={N}",
            )

        # Overlay fitted power law (from N=1000)
        fit     = results[n][1000]["fit"]
        gamma_f = fit["gamma"]
        alpha_c = fit["alpha"]
        ax.semilogy(
            j_fine,
            alpha_c * j_fine ** gamma_f,
            "k-",
            linewidth=1.5,
            label=rf"fit $\gamma$={gamma_f:.3f} (pred {gamma_pred:.3f})",
        )

        ax.set_title(f"n = {n}", fontsize=13)
        ax.set_xlabel("j", fontsize=11)
        ax.set_ylabel(r"$E_j$", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Combine N=1000 and N=1001 eigenvalues interleaved
        pos1k  = results[n][1000]["nonneg_eigs"][:J_MAX_FIT + 1]
        pos1k1 = results[n][1001]["nonneg_eigs"][:J_MAX_FIT + 1]
        combined = np.sort(np.concatenate([pos1k, pos1k1]))
        combined = combined[combined > 0]

    fig.suptitle(
        "Exp 2 – Spectral Structure: Non-Negative Eigenvalues vs Index j\n"
        r"$E_j = \alpha j^\gamma$ power-law fit",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp2_spectral_structure.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")

    # Second figure: interleaved eigenvalues
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
    axes2 = axes2.flatten()
    for idx, n in enumerate(N_ORDERS):
        ax = axes2[idx]
        pos1k  = results[n][1000]["nonneg_eigs"][:J_MAX_FIT + 1]
        pos1k1 = results[n][1001]["nonneg_eigs"][:J_MAX_FIT + 1]
        valid1k  = pos1k  > 0
        valid1k1 = pos1k1 > 0
        j_1k  = np.arange(len(pos1k))[valid1k]
        j_1k1 = np.arange(len(pos1k1))[valid1k1]

        combined_vals = np.sort(
            np.concatenate([pos1k[valid1k], pos1k1[valid1k1]])
        )
        ax.semilogy(
            np.arange(len(combined_vals)), combined_vals,
            "k.-", linewidth=0.8, markersize=4, label="interleaved"
        )
        ax.semilogy(j_1k, pos1k[valid1k], "bo", markersize=5, label="N=1000")
        ax.semilogy(j_1k1, pos1k1[valid1k1], "rx", markersize=5, label="N=1001")
        ax.set_title(f"n = {n} (interleaved)", fontsize=12)
        ax.set_xlabel("j (interleaved)", fontsize=11)
        ax.set_ylabel(r"$E_j$", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig2.suptitle("Exp 2 – Interleaved Eigenvalues from N=1000 and N=1001", fontsize=13)
    plt.tight_layout()
    out_path2 = os.path.join(RESULTS_DIR, "exp2_interleaved_spectrum.png")
    plt.savefig(out_path2, dpi=150)
    plt.close()
    print(f"Figure saved: {out_path2}")


def summarise_experiment_2(results: dict) -> dict:
    """Return summary metrics."""
    summary: dict = {}
    for n in N_ORDERS:
        summary[n] = {}
        for N in N_VALUES:
            fit = results[n][N]["fit"]
            summary[n][N] = {
                "gamma":     fit["gamma"],
                "alpha":     fit["alpha"],
                "r_squared": fit["r_squared"],
                "n_zero":    results[n][N]["n_zero"],
            }
    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_experiment_2()
    plot_experiment_2(results)
    metrics = summarise_experiment_2(results)

    print("\n=== Exp 2 Summary ===")
    for n in N_ORDERS:
        gamma_pred = PREDICTED_GAMMA[n]
        for N in N_VALUES:
            m = metrics[n][N]
            print(
                f"n={n}, N={N}: γ_fit={m['gamma']:.3f} "
                f"(pred {gamma_pred:.3f}), R²={m['r_squared']:.5f}"
            )
