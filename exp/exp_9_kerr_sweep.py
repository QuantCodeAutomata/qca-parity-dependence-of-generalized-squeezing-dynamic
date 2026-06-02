"""
Experiment 9 – Kerr Parameter Sweep at Fixed N=1000 (Fig. 11).

Four sub-experiments at N=1000, r ∈ [0, 2]:
  (a) n=3, h=2: K  ∈ {0.2, 0.3, …, 0.9}    (quadratic Kerr, all above dominance)
  (b) n=3, h=4: K₄ ∈ {2e-6, 3e-6, …, 9e-6}  (quartic Kerr)
  (c) n=4, h=4: K₄ ∈ {2e-5, 3e-5, …, 9e-5}  (quartic Kerr)
  (d) n=4, h=2: K  ∈ {2.2, 2.3, …, 2.9}      (quadratic Kerr, all K > 2 = ESA)
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from src.dynamics import simulate_dynamics_eigh   # always dense (N=1000)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
N_FIXED  = 1000
R_MAX    = 2.0
N_STEPS  = 201          # 0.00, 0.01, …, 2.00

SUB_EXPS = {
    "a": {"n": 3, "h": 2, "K_vals": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
          "label": "(a) n=3, h=2 (quad Kerr)"},
    "b": {"n": 3, "h": 4, "K_vals": [2e-6, 3e-6, 4e-6, 5e-6, 6e-6, 7e-6, 8e-6, 9e-6],
          "label": "(b) n=3, h=4 (quart Kerr)"},
    "c": {"n": 4, "h": 4, "K_vals": [2e-5, 3e-5, 4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5],
          "label": "(c) n=4, h=4 (quart Kerr)"},
    "d": {"n": 4, "h": 2, "K_vals": [2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9],
          "label": "(d) n=4, h=2 (quad Kerr, K>2)"},
}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def run_experiment_9() -> dict:
    """Run all 4 sub-experiments at N=1000."""
    results: dict = {}

    for key, cfg in SUB_EXPS.items():
        n       = cfg["n"]
        h       = cfg["h"]
        K_vals  = cfg["K_vals"]
        label   = cfg["label"]
        results[key] = {}
        print(f"\n--- Sub-exp {label} ---")

        for K in K_vals:
            r_vals, avg_n = simulate_dynamics_eigh(n, N_FIXED, R_MAX, N_STEPS, K=K, h=h)
            assert abs(avg_n[0]) < 1e-10
            results[key][K] = (r_vals, avg_n)
            print(f"  K={K:.2e}: max⟨n̂⟩={np.max(avg_n):.4f}")

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_experiment_9(results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    panels = [("a", axes[0, 0]), ("b", axes[0, 1]),
              ("c", axes[1, 0]), ("d", axes[1, 1])]

    cmap = cm.viridis
    n_curves = 8

    for key, ax in panels:
        cfg    = SUB_EXPS[key]
        K_vals = cfg["K_vals"]
        label  = cfg["label"]
        colors = [cmap(k / (n_curves - 1)) for k in range(n_curves)]

        for ci, K in enumerate(K_vals):
            r_vals, avg_n = results[key][K]
            ax.plot(r_vals, avg_n, color=colors[ci], linewidth=1.4,
                    label=f"K={K:.2e}")

        ax.set_title(label, fontsize=11)
        ax.set_xlabel("r", fontsize=11)
        ax.set_ylabel(r"$\langle \hat{n} \rangle$", fontsize=11)
        ax.grid(True, alpha=0.3)

        # Compact legend (just first/last K)
        handles, lbls = ax.get_legend_handles_labels()
        selected = [0, -1]
        ax.legend(
            [handles[i] for i in selected],
            [lbls[i] for i in selected],
            fontsize=8, loc="upper right",
        )

        # Add colorbar manually
        sm = cm.ScalarMappable(
            cmap=cmap,
            norm=plt.Normalize(vmin=K_vals[0], vmax=K_vals[-1]),
        )
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="K", fraction=0.05, pad=0.02)

    fig.suptitle(
        "Exp 9 – Kerr Sweep at N=1000: Continuous K-Dependence of Dynamics\n"
        r"$\langle\hat{n}\rangle(r)$, r $\in$ [0,2]",
        fontsize=13,
    )
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "exp9_kerr_sweep.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nFigure saved: {out_path}")


def summarise_experiment_9(results: dict) -> dict:
    """Summary statistics for each sub-experiment."""
    summary: dict = {}
    for key, cfg in SUB_EXPS.items():
        K_vals = cfg["K_vals"]
        summary[key] = {}
        for K in K_vals:
            _, avg_n = results[key][K]
            summary[key][K] = {
                "max_avg_photon": float(np.max(avg_n)),
                "min_avg_photon": float(np.min(avg_n)),
            }
    return summary


if __name__ == "__main__":
    results = run_experiment_9()
    summary = summarise_experiment_9(results)
    plot_experiment_9(results)

    print("\n=== Exp 9 Summary ===")
    for key, cfg in SUB_EXPS.items():
        print(f"\n{cfg['label']}:")
        for K in cfg["K_vals"]:
            s = summary[key][K]
            print(f"  K={K:.2e}: max={s['max_avg_photon']:.4f}  min={s['min_avg_photon']:.4f}")
