"""
Experiment 4 – Large Eigenvalue Power-Law Scaling with Truncation Size (Fig. 6).

Hypothesis: E_max ∝ N^α where α ≈ n/2.
Expected: α ≈ {0.51, 1.01, 1.51, 2.01} for n = {1, 2, 3, 4}.

Three spectral positions are tested per n:
  - N-1      (maximum eigenvalue)
  - 3N/4     (upper quartile)
  - 11N/20   (slightly above centre)
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.spectral import (
    compute_eigenvalues,
    extract_spectral_positions,
    fit_large_eigenvalue_scaling,
)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_ORDERS     = [1, 2, 3, 4]
EVEN_N_LIST  = [1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000]
PREDICTED_ALPHA = {1: 0.51, 2: 1.01, 3: 1.51, 4: 2.01}
SPECTRAL_POSITIONS = ["max", "upper_q", "mid_plus"]

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def run_experiment_4() -> dict:
    """Compute eigenvalues at three spectral positions for all (n, N)."""
    results: dict = {}

    for n in N_ORDERS:
        results[n] = {pos: [] for pos in SPECTRAL_POSITIONS}
        print(f"\n--- n = {n} ---")
        for N in EVEN_N_LIST:
            eigs = compute_eigenvalues(n, N)
            pos_dict = extract_spectral_positions(eigs, N)
            for pos in SPECTRAL_POSITIONS:
                results[n][pos].append(pos_dict[pos])
            print(f"  N={N:6d}: E_max={pos_dict['max']:.3e}  "
                  f"E_3q={pos_dict['upper_q']:.3e}  "
                  f"E_mp={pos_dict['mid_plus']:.3e}")

        # Convert to arrays
        for pos in SPECTRAL_POSITIONS:
            results[n][pos] = np.array(results[n][pos])

    return results


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_scalings(results: dict) -> dict:
    fits: dict = {}
    N_arr = np.array(EVEN_N_LIST, dtype=float)

    for n in N_ORDERS:
        fits[n] = {}
        pred_alpha = PREDICTED_ALPHA[n]
        for pos in SPECTRAL_POSITIONS:
            E_arr = results[n][pos]
            fit   = fit_large_eigenvalue_scaling(N_arr, E_arr)
            fits[n][pos] = fit
            print(
                f"n={n}, {pos:8s}: α_fit={fit['alpha']:.3f}  "
                f"(pred {pred_alpha:.2f})  R²={fit['r_squared']:.5f}"
            )

    return fits


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_4(results: dict, fits: dict) -> None:
    """Log-log plots of eigenvalue vs N for the three spectral positions."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    N_arr   = np.array(EVEN_N_LIST, dtype=float)
    N_fine  = np.logspace(np.log10(N_arr.min()), np.log10(N_arr.max()), 200)

    pos_styles = {
        "max":      {"color": "red",    "marker": "o", "label": "E_max (N−1)"},
        "upper_q":  {"color": "blue",   "marker": "s", "label": "E at 3N/4"},
        "mid_plus": {"color": "green",  "marker": "^", "label": "E at 11N/20"},
    }

    for idx, n in enumerate(N_ORDERS):
        ax = axes[idx]
        pred_alpha = PREDICTED_ALPHA[n]

        for pos, style in pos_styles.items():
            E_arr = results[n][pos]
            ax.loglog(N_arr, E_arr,
                      marker=style["marker"], color=style["color"],
                      linestyle="none", markersize=6, label=style["label"])

            fit    = fits[n][pos]
            E_line = fit["C"] * N_fine ** fit["alpha"]
            ax.loglog(N_fine, E_line,
                      color=style["color"], linestyle="--", linewidth=1.2,
                      label=rf"$\alpha$={fit['alpha']:.3f}")

        ax.set_title(
            f"n = {n}  (pred α={pred_alpha:.2f})", fontsize=13
        )
        ax.set_xlabel("N", fontsize=11)
        ax.set_ylabel("Eigenvalue", fontsize=11)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Exp 4 – Large Eigenvalue Scaling: E ∝ N^α\n"
        "Spectral positions: max, 3N/4, 11N/20",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp4_large_eigenvalue_scaling.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_experiment_4()
    print("\n=== Power-Law Fitting ===")
    fits = fit_scalings(results)
    plot_experiment_4(results, fits)

    print("\n=== Exp 4 Summary ===")
    N_arr = np.array(EVEN_N_LIST, dtype=float)
    for n in N_ORDERS:
        pred = PREDICTED_ALPHA[n]
        for pos in SPECTRAL_POSITIONS:
            f = fits[n][pos]
            print(f"  n={n}, {pos:8s}: α={f['alpha']:.3f} (pred {pred:.2f}), R²={f['r_squared']:.5f}")
