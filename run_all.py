"""
run_all.py – Execute all nine experiments in sequence and write RESULTS.md.

Usage:
    python run_all.py

Each experiment is imported and run, then a comprehensive RESULTS.md is
written to results/RESULTS.md summarising every key metric.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

# Ensure project root is on path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Experiment imports
# ---------------------------------------------------------------------------

from exp.exp_1_parity_dependence import (
    run_experiment_1, plot_experiment_1, summarise_experiment_1,
)
from exp.exp_2_spectral_structure import (
    run_experiment_2, plot_experiment_2, summarise_experiment_2,
)
from exp.exp_3_eigenvalue_convergence import (
    run_experiment_3, fit_asymptotic, plot_fig4, plot_fig5,
)
from exp.exp_4_large_eigenvalue_scaling import (
    run_experiment_4, fit_scalings, plot_experiment_4,
)
from exp.exp_5_kerr_n3_quadratic import (
    run_experiment_5, compute_convergence_metrics, plot_experiment_5,
    dominance_ratio,
)
from exp.exp_6_kerr_n3_quartic import (
    run_experiment_6, compute_metrics as compute_metrics_6,
    plot_experiment_6, dominance_quartic_n3,
)
from exp.exp_7_kerr_n4_quartic import (
    run_experiment_7, compute_metrics as compute_metrics_7,
    plot_experiment_7, dominance_quartic_n4,
)
from exp.exp_8_kerr_n4_critical import (
    run_experiment_8, compute_phase_metrics,
    plot_experiment_8_main, plot_parity_gap_vs_K, plot_max_photon_vs_K,
)
from exp.exp_9_kerr_sweep import (
    run_experiment_9, plot_experiment_9, summarise_experiment_9,
)

# Module-level constant look-ups
import exp.exp_5_kerr_n3_quadratic as _e5
import exp.exp_6_kerr_n3_quartic   as _e6
import exp.exp_7_kerr_n4_quartic   as _e7
import exp.exp_8_kerr_n4_critical  as _e8


# ---------------------------------------------------------------------------
# Runner helper
# ---------------------------------------------------------------------------

def run_with_timing(name: str, fn):
    """Run fn(), catch any exception, and return (result, elapsed_seconds)."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        result = fn()
        elapsed = time.time() - t0
        print(f"  ✓ Completed in {elapsed:.1f}s")
        return result, elapsed
    except Exception as exc:           # noqa: BLE001
        elapsed = time.time() - t0
        print(f"  ✗ FAILED after {elapsed:.1f}s: {exc}")
        traceback.print_exc()
        return None, elapsed


def main() -> None:
    timings: dict[str, float] = {}
    all_metrics: dict         = {}

    # -----------------------------------------------------------------------
    # Exp 1
    # -----------------------------------------------------------------------
    res1, t1 = run_with_timing("Exp 1 – Parity Dependence (Fig 1)", run_experiment_1)
    timings["exp1"] = t1
    if res1 is not None:
        plot_experiment_1(res1)
        all_metrics["exp1"] = summarise_experiment_1(res1)

    # -----------------------------------------------------------------------
    # Exp 2
    # -----------------------------------------------------------------------
    res2, t2 = run_with_timing("Exp 2 – Spectral Structure (Fig 2)", run_experiment_2)
    timings["exp2"] = t2
    if res2 is not None:
        plot_experiment_2(res2)
        all_metrics["exp2"] = summarise_experiment_2(res2)

    # -----------------------------------------------------------------------
    # Exp 3
    # -----------------------------------------------------------------------
    res3, t3 = run_with_timing("Exp 3 – Eigenvalue Convergence (Figs 4+5)", run_experiment_3)
    timings["exp3"] = t3
    if res3 is not None:
        fits3 = fit_asymptotic(res3)
        plot_fig4(res3)
        plot_fig5(res3, fits3)
        all_metrics["exp3"] = fits3          # keyed by n: {E0, beta, r_squared, method}

    # -----------------------------------------------------------------------
    # Exp 4
    # -----------------------------------------------------------------------
    res4, t4 = run_with_timing("Exp 4 – Large Eigenvalue Scaling (Fig 6)", run_experiment_4)
    timings["exp4"] = t4
    if res4 is not None:
        fits4 = fit_scalings(res4)
        plot_experiment_4(res4, fits4)
        all_metrics["exp4"] = fits4          # keyed by n then pos: {alpha, r_squared, ...}

    # -----------------------------------------------------------------------
    # Exp 5
    # -----------------------------------------------------------------------
    res5, t5 = run_with_timing("Exp 5 – Quadratic Kerr n=3 (Fig 3)", run_experiment_5)
    timings["exp5"] = t5
    if res5 is not None:
        m5 = compute_convergence_metrics(res5)
        plot_experiment_5(res5, m5)
        all_metrics["exp5"] = m5             # keyed by K: {parity_gap_N1000, ...}

    # -----------------------------------------------------------------------
    # Exp 6
    # -----------------------------------------------------------------------
    res6, t6 = run_with_timing("Exp 6 – Quartic Kerr n=3 (Fig 8)", run_experiment_6)
    timings["exp6"] = t6
    if res6 is not None:
        m6 = compute_metrics_6(res6)
        plot_experiment_6(res6, m6)
        all_metrics["exp6"] = m6             # keyed by K4: {parity_gap_N1000, ...}

    # -----------------------------------------------------------------------
    # Exp 7
    # -----------------------------------------------------------------------
    res7, t7 = run_with_timing("Exp 7 – Quartic Kerr n=4 (Fig 9)", run_experiment_7)
    timings["exp7"] = t7
    if res7 is not None:
        m7 = compute_metrics_7(res7)
        plot_experiment_7(res7, m7)
        all_metrics["exp7"] = m7

    # -----------------------------------------------------------------------
    # Exp 8
    # -----------------------------------------------------------------------
    res8, t8 = run_with_timing("Exp 8 – Critical Kerr K=2 (Fig 10)", run_experiment_8)
    timings["exp8"] = t8
    if res8 is not None:
        m8 = compute_phase_metrics(res8)
        plot_experiment_8_main(res8, m8)
        plot_parity_gap_vs_K(m8)
        plot_max_photon_vs_K(res8)
        all_metrics["exp8"] = m8             # keyed by K: {parity_gap_large_N, ...}

    # -----------------------------------------------------------------------
    # Exp 9
    # -----------------------------------------------------------------------
    res9, t9 = run_with_timing("Exp 9 – Kerr Parameter Sweep (Fig 11)", run_experiment_9)
    timings["exp9"] = t9
    if res9 is not None:
        plot_experiment_9(res9)
        all_metrics["exp9"] = summarise_experiment_9(res9)

    # -----------------------------------------------------------------------
    # Write RESULTS.md
    # -----------------------------------------------------------------------
    _write_results_md(all_metrics, timings)
    print("\n\nAll experiments complete. Results written to results/RESULTS.md")


# ---------------------------------------------------------------------------
# RESULTS.md writer
# ---------------------------------------------------------------------------

def _fmt_float(v) -> str:
    try:
        return f"{float(v):.6g}"
    except Exception:
        return str(v)


def _write_results_md(metrics: dict, timings: dict) -> None:  # noqa: C901
    lines = [
        "# Experiment Results: Parity Dependence of Generalised Squeezing Dynamics",
        "",
        "_Generated automatically by `run_all.py`_",
        "",
        "---",
        "",
    ]

    total_time = sum(timings.values())
    lines += [
        f"**Total runtime:** {total_time:.1f}s",
        "",
        "## Summary Table",
        "",
        "| Experiment | Status | Runtime (s) |",
        "|-----------|--------|-------------|",
    ]
    for key, t in timings.items():
        status = "✓" if key in metrics else "✗ FAILED"
        lines.append(f"| {key} | {status} | {t:.1f} |")
    lines.append("")

    # -----------------------------------------------------------------------
    # Exp 1
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 1 – Parity Dependence of Generalised Squeezing Dynamics", ""]
    if "exp1" in metrics:
        m1 = metrics["exp1"]
        lines.append("### max⟨n̂⟩ for each (n, N):")
        lines.append("")
        lines.append("| n | N=1000 | N=1001 | N=2000 | N=2001 |")
        lines.append("|---|--------|--------|--------|--------|")
        for n in [1, 2, 3, 4, 5, 6]:
            if n in m1:
                row = [str(n)]
                for N in [1000, 1001, 2000, 2001]:
                    if N in m1[n]:
                        row.append(_fmt_float(m1[n][N].get("max_avg_photon", "?")))
                    else:
                        row.append("—")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        lines.append("### Parity analysis (n=5, n=6):")
        lines.append("")
        for n in [5, 6]:
            if n in m1 and "parity_gap" in m1[n]:
                pg  = _fmt_float(m1[n]["parity_gap"])
                de  = _fmt_float(m1[n]["diff_even_N"])
                do_ = _fmt_float(m1[n]["diff_odd_N"])
                lines.append(f"- **n={n}**: parity gap={pg}, even-N diff={de}, odd-N diff={do_}")
        lines.append("")
        lines.append("**Expected**: n=5 odd-N max ≈ 0.4, n=6 odd-N max ≈ 0.09;")
        lines.append("parity gap >> even-N diff and odd-N diff for n=5,6.")
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 2
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 2 – Spectral Structure and Power-Law Scaling", ""]
    if "exp2" in metrics:
        m2 = metrics["exp2"]
        lines.append("### Fitted γ vs predicted (E_j = α · j^γ, j=1..20):")
        lines.append("")
        lines.append("| n | N | γ_fit | γ_pred | R² |")
        lines.append("|---|---|-------|--------|-----|")
        pred = {1: 1.001, 2: 1.217, 3: 1.590, 4: 2.035}
        for n in [1, 2, 3, 4]:
            if n in m2:
                for N in [1000, 1001]:
                    if N in m2[n]:
                        d = m2[n][N]
                        lines.append(
                            f"| {n} | {N} | {_fmt_float(d['gamma'])} "
                            f"| {pred[n]} | {_fmt_float(d['r_squared'])} |"
                        )
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 3  (fits3 keyed by n -> {E0, beta, r_squared, method, C})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 3 – Smallest Positive Eigenvalue Convergence", ""]
    if "exp3" in metrics:
        m3 = metrics["exp3"]
        lines.append("### Asymptotic values E₀:")
        lines.append("")
        lines.append("| n | E₀ (fitted) | E₀ (predicted) | β | R² |")
        lines.append("|---|-------------|----------------|---|-----|")
        pred_e0 = {1: 0.0, 2: 0.0, 3: 1.764, 4: 4.281615}
        for n in [1, 2, 3, 4]:
            if n in m3:
                d = m3[n]
                lines.append(
                    f"| {n} | {_fmt_float(d.get('E0', '?'))} | {pred_e0[n]} "
                    f"| {_fmt_float(d.get('beta', '?'))} "
                    f"| {_fmt_float(d.get('r_squared', '?'))} |"
                )
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 4  (fits4 keyed by n -> pos -> {alpha, C, r_squared})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 4 – Large Eigenvalue Power-Law Scaling (E ∝ N^α)", ""]
    if "exp4" in metrics:
        m4 = metrics["exp4"]
        lines.append("### Fitted α vs predicted (α ≈ n/2):")
        lines.append("")
        lines.append("| n | Position | α_fit | α_pred | R² |")
        lines.append("|---|----------|-------|--------|-----|")
        pred_a = {1: 0.51, 2: 1.01, 3: 1.51, 4: 2.01}
        for n in [1, 2, 3, 4]:
            if n in m4:
                for pos in m4[n]:
                    d = m4[n][pos]
                    lines.append(
                        f"| {n} | {pos} | {_fmt_float(d.get('alpha', '?'))} "
                        f"| {pred_a.get(n, '?')} | {_fmt_float(d.get('r_squared', '?'))} |"
                    )
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 5  (m5 keyed by K -> {parity_gap_N1000, parity_gap_N10000, even_N_diff, odd_N_diff})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 5 – Quadratic Kerr Regularisation of n=3 (Fig 3)", ""]
    if "exp5" in metrics:
        m5 = metrics["exp5"]
        K_VALUES_5 = _e5.K_VALUES
        lines.append("### Parity gap and Kerr dominance condition K·√(3N):")
        lines.append("")
        lines.append("| K | Dom (N=1000) | Parity gap (N=1000) | Even-N diff | Odd-N diff |")
        lines.append("|---|-------------|---------------------|-------------|------------|")
        for K in K_VALUES_5:
            if K in m5:
                d   = m5[K]
                dom = _fmt_float(dominance_ratio(K, _e5.N_VAL, 1000))
                pg1 = _fmt_float(d.get("parity_gap_N1000", "?"))
                evd = _fmt_float(d.get("even_N_diff", "?"))
                odd = _fmt_float(d.get("odd_N_diff", "?"))
                lines.append(f"| {K:.0e} | {dom} | {pg1} | {evd} | {odd} |")
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 6  (m6 keyed by K4 -> {parity_gap_N1000, parity_gap_N10000, even_N_diff, odd_N_diff})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 6 – Quartic Kerr Regularisation of n=3 (Fig 8)", ""]
    if "exp6" in metrics:
        m6       = metrics["exp6"]
        K4_LIST  = _e6.K4_VALUES
        lines.append("### Kerr dominance K₄·(3N)^{5/2}/24 and parity gaps:")
        lines.append("")
        lines.append("| K₄ | Dom (N=1000) | Parity gap (N=1000) | Parity gap (N=2000) |")
        lines.append("|----|-------------|---------------------|---------------------|")
        for K4 in K4_LIST:
            if K4 in m6:
                d   = m6[K4]
                dom = _fmt_float(dominance_quartic_n3(K4, 1000))
                pg1 = _fmt_float(d.get("parity_gap_N1000", "?"))
                pg2 = _fmt_float(d.get("parity_gap_N2000", "?"))
                lines.append(f"| {K4:.0e} | {dom} | {pg1} | {pg2} |")
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 7  (m7 keyed by K4 -> {parity_gap_N1000, parity_gap_N2000})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 7 – Quartic Kerr Regularisation of n=4 (Fig 9)", ""]
    if "exp7" in metrics:
        m7       = metrics["exp7"]
        K4_LIST7 = _e7.K4_VALUES
        lines.append("### Kerr dominance K₄·(4N)²/24 and parity gaps:")
        lines.append("")
        lines.append("| K₄ | Dom (N=1000) | Parity gap (N=1000) | Parity gap (N=2000) |")
        lines.append("|----|-------------|---------------------|---------------------|")
        for K4 in K4_LIST7:
            if K4 in m7:
                d   = m7[K4]
                dom = _fmt_float(dominance_quartic_n4(K4, 1000))
                pg1 = _fmt_float(d.get("parity_gap_N1000", "?"))
                pg2 = _fmt_float(d.get("parity_gap_N2000", "?"))
                lines.append(f"| {K4:.0e} | {dom} | {pg1} | {pg2} |")
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 8  (m8 keyed by K -> {parity_gap_large_N, even_N_diff, odd_N_diff,
    #                            max_photon_even, max_photon_odd})
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 8 – Critical Kerr K=2 Phase Transition (Fig 10)", ""]
    if "exp8" in metrics:
        m8       = metrics["exp8"]
        K_LIST8  = _e8.K_VALUES
        lines.append("### Parity gap and max⟨n̂⟩ for each K (n=4, h=2):")
        lines.append("")
        lines.append("| K | Parity gap (large N) | Even-N diff | Odd-N diff | max⟨n̂⟩ (even) |")
        lines.append("|---|---------------------|-------------|------------|----------------|")
        for K in K_LIST8:
            if K in m8:
                d   = m8[K]
                pg  = _fmt_float(d.get("parity_gap_large_N", "?"))
                evd = _fmt_float(d.get("even_N_diff", "?"))
                odd = _fmt_float(d.get("odd_N_diff", "?"))
                mxe = _fmt_float(d.get("max_photon_even", "?"))
                lines.append(f"| {K} | {pg} | {evd} | {odd} | {mxe} |")
        lines.append("")
        lines.append("**Expected**: parity gap ≈ 0 for K>2; max⟨n̂⟩ peaks at K=2.0.")
        lines.append("")

    # -----------------------------------------------------------------------
    # Exp 9
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Exp 9 – Kerr Parameter Sweep (Fig 11)", ""]
    if "exp9" in metrics:
        m9 = metrics["exp9"]
        lines.append("### Summary of K-sweep at N=1000:")
        lines.append("")
        for sub in ["a", "b", "c", "d"]:
            if sub in m9:
                d = m9[sub]
                lines.append(f"**Sub-exp ({sub})**:")
                lines.append(f"  - K range: {d.get('K_range', '?')}")
                lines.append(f"  - max⟨n̂⟩ range: {d.get('max_n_range', '?')}")
                lines.append(f"  - Oscillation character: {d.get('osc_char', '?')}")
                lines.append("")

    # -----------------------------------------------------------------------
    # Generated plots
    # -----------------------------------------------------------------------
    lines += ["---", "", "## Generated Figures", ""]
    lines.append("All figures are saved in `results/`:")
    lines.append("")
    plots = [
        ("exp1_parity_dependence.png",           "Exp 1 – ⟨n̂⟩(r) for n=1..6, N=1000/1001/2000/2001"),
        ("exp2_spectral_structure.png",          "Exp 2 – E_j vs j with power-law fit"),
        ("exp2_interleaved_spectrum.png",        "Exp 2 – Interleaved eigenvalues N=1000 & N=1001"),
        ("exp3_fig4_eigenvalue_convergence.png", "Exp 3 – 10 smallest eigenvalues vs N"),
        ("exp3_fig5_asymptotic.png",             "Exp 3 – E_min vs N with asymptotic fit"),
        ("exp4_large_eigenvalue_scaling.png",    "Exp 4 – E_max ∝ N^α power-law scaling"),
        ("exp5_kerr_n3_quadratic.png",           "Exp 5 – Quadratic Kerr regularisation n=3"),
        ("exp6_kerr_n3_quartic.png",             "Exp 6 – Quartic Kerr regularisation n=3"),
        ("exp7_kerr_n4_quartic.png",             "Exp 7 – Quartic Kerr regularisation n=4"),
        ("exp8_kerr_n4_critical.png",            "Exp 8 – Phase transition at K=2 (n=4)"),
        ("exp8_parity_gap_vs_K.png",             "Exp 8 – Parity gap vs K"),
        ("exp8_max_photon_vs_K.png",             "Exp 8 – Max ⟨n̂⟩ vs K"),
        ("exp9_kerr_sweep.png",                  "Exp 9 – Kerr parameter sweep at N=1000"),
    ]
    for fname, desc in plots:
        lines.append(f"- `{fname}` — {desc}")
    lines.append("")

    # -----------------------------------------------------------------------
    # Write file
    # -----------------------------------------------------------------------
    md_path = RESULTS_DIR / "RESULTS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRESULTS.md written to {md_path}")


if __name__ == "__main__":
    main()
