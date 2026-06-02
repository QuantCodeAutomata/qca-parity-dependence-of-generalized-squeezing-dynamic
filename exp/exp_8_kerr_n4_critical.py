"""
Experiment 8 – Critical Kerr Parameter K=2 Phase Transition for n=4 Quadratic Kerr (Fig. 10).

Proposition IV.3 predicts:
  K < 2 → not essentially self-adjoint (parity dependence persists)
  K = 2 → critical (even-N agree, odd-N agree, but even ≠ odd; peak ⟨n̂⟩)
  K > 2 → essentially self-adjoint (all N values agree)

n=4, h=2, K ∈ {1.8, 1.9, 2.0, 2.1}, N ∈ {1000, 1001, 10000, 10001},
r ∈ [0, 2], δr = 0.01.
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
N_VAL    = 4
H_VAL    = 2
K_VALUES  = [1.8, 1.9, 2.0, 2.1]
N_VALUES  = [1000, 1001, 2000, 2001]
R_MAX     = 2.0
N_STEPS   = 201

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

def run_experiment_8() -> dict:
    results: dict = {}

    for K in K_VALUES:
        results[K] = {}
        print(f"\n--- K = {K} ---")
        for N in N_VALUES:
            r_vals, avg_n = simulate_dynamics(N_VAL, N, R_MAX, N_STEPS, K=K, h=H_VAL)
            assert abs(avg_n[0]) < 1e-10
            results[K][N] = (r_vals, avg_n)
            print(f"  N={N:6d}: max⟨n̂⟩={np.max(avg_n):.4f}")

    return results


# ---------------------------------------------------------------------------
# Phase transition analysis
# ---------------------------------------------------------------------------

def compute_phase_metrics(results: dict) -> dict:
    metrics: dict = {}
    for K in K_VALUES:
        _, a1k   = results[K][1000]
        _, a10k  = results[K][2000]
        _, a1k1  = results[K][1001]
        _, a10k1 = results[K][2001]

        parity_gap_large = float(np.max(np.abs(a10k - a10k1)))
        even_N_diff      = float(np.max(np.abs(a1k  - a10k)))
        odd_N_diff       = float(np.max(np.abs(a1k1 - a10k1)))
        max_photon_even  = float(np.max(a10k))
        max_photon_odd   = float(np.max(a10k1))

        metrics[K] = {
            "parity_gap_large_N": parity_gap_large,
            "even_N_diff":        even_N_diff,
            "odd_N_diff":         odd_N_diff,
            "max_photon_even":    max_photon_even,
            "max_photon_odd":     max_photon_odd,
        }
    return metrics


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_8_main(results: dict, metrics: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for idx, K in enumerate(K_VALUES):
        ax = axes[idx]
        for N, style in CURVE_STYLES.items():
            r_vals, avg_n = results[K][N]
            ax.plot(r_vals, avg_n,
                    color=style["color"], ls=style["ls"],
                    lw=style["lw"], label=style["label"])

        if K < 2.0:
            regime = "NOT ESA (K < 2)"
        elif K == 2.0:
            regime = "CRITICAL (K = 2)"
        else:
            regime = "ESA (K > 2)"

        ax.set_title(f"K = {K}  [{regime}]", fontsize=11)
        ax.set_xlabel("r", fontsize=11)
        ax.set_ylabel(r"$\langle \hat{n} \rangle$", fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        m = metrics[K]
        ax.text(
            0.02, 0.97,
            f"parity gap (N=2k): {m['parity_gap_large_N']:.4f}",
            transform=ax.transAxes, fontsize=7,
            verticalalignment="top", color="purple",
        )

    fig.suptitle(
        "Exp 8 – Critical K=2 Phase Transition for n=4, h=2\n"
        r"$\langle\hat{n}\rangle(r)$, r $\in$ [0,2]",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp8_kerr_n4_critical.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


def plot_parity_gap_vs_K(metrics: dict) -> None:
    """Supplementary: parity gap vs K to visualise the sharp transition."""
    K_arr  = np.array(K_VALUES)
    pg_arr = np.array([metrics[K]["parity_gap_large_N"] for K in K_VALUES])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(K_arr, pg_arr, "bo-", linewidth=1.5, markersize=8)
    ax.axvline(2.0, color="red", linestyle="--", linewidth=1.5, label="K=2 (critical)")
    ax.set_xlabel("K", fontsize=12)
    ax.set_ylabel("Parity gap (max |even−odd|)", fontsize=12)
    ax.set_title("Exp 8 – Parity Gap vs Kerr Parameter K (n=4, h=2, N=2000)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp8_parity_gap_vs_K.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Figure saved: {out_path}")


def plot_max_photon_vs_K(results: dict) -> None:
    """Max ⟨n̂⟩ vs K to identify peak at K=2."""
    K_arr = np.array(K_VALUES)
    max_n_even = np.array([np.max(results[K][2000][1]) for K in K_VALUES])
    max_n_odd  = np.array([np.max(results[K][2001][1]) for K in K_VALUES])

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(K_arr, max_n_even, "bo-", linewidth=1.5, markersize=8, label="N=2000 (even)")
    ax.plot(K_arr, max_n_odd,  "rs-", linewidth=1.5, markersize=8, label="N=2001 (odd)")
    ax.axvline(2.0, color="k", linestyle="--", linewidth=1.5, label="K=2 critical")
    ax.set_xlabel("K", fontsize=12)
    ax.set_ylabel(r"max $\langle \hat{n} \rangle$", fontsize=12)
    ax.set_title("Exp 8 – Max Photon Number vs K (n=4, h=2)", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp8_max_photon_vs_K.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Figure saved: {out_path}")


if __name__ == "__main__":
    results = run_experiment_8()
    metrics = compute_phase_metrics(results)

    print("\n=== Exp 8 Summary ===")
    for K in K_VALUES:
        m = metrics[K]
        label = "CRITICAL" if K == 2.0 else ("NOT_ESA" if K < 2 else "ESA")
        print(
            f"K={K}  [{label}]  "
            f"parity_gap(N=2k)={m['parity_gap_large_N']:.4f}  "
            f"even_N_diff={m['even_N_diff']:.4f}  "
            f"odd_N_diff={m['odd_N_diff']:.4f}"
        )

    plot_experiment_8_main(results, metrics)
    plot_parity_gap_vs_K(metrics)
    plot_max_photon_vs_K(results)
