# Parity Dependence of Generalized Squeezing Dynamics

Quantum simulation study of finite-dimensional truncations of the generalized
squeezing Hamiltonian $\hat{H}_n$ ($n \geq 3$), demonstrating that even-N and
odd-N truncations converge to two distinct dynamical limits.

## Overview

This repository reproduces Figures 1–11 from a theoretical quantum optics paper
analyzing the spectral and dynamical properties of the operators

$$\hat{H}_n = i\hat{a}^n - i(\hat{a}^\dagger)^n, \qquad n \in \{1,2,3,4,5,6\}$$

restricted to the invariant subspace
$\mathcal{H}_n = \operatorname{span}\{|jn\rangle : j = 0,1,2,\dots\}$.

Key results:
- For $n \geq 5$ the truncated dynamics converges to **two distinct limits**
  depending on whether $N$ is even or odd.
- For $n = 1,2$ no parity dependence exists; dynamics is smooth and unbounded.
- For $n = 3,4$ the oscillation amplitude grows without bound (no convergence).
- Kerr regularization $K(\hat{a}^\dagger)^h \hat{a}^h / h!$ eliminates parity
  dependence when the dominance condition is satisfied.

## Repository Structure

```
.
├── data/          # (no external data; all inputs are analytically constructed)
├── src/
│   ├── hamiltonian.py   # Hamiltonian construction (tridiagonal, Kerr diagonal)
│   ├── dynamics.py      # Time evolution via eigendecomposition / expm_multiply
│   └── spectral.py      # Spectral analysis, power-law fitting, asymptotic E₀
├── exp/
│   ├── exp_1_parity_dependence.py
│   ├── exp_2_spectral_structure.py
│   ├── exp_3_eigenvalue_convergence.py
│   ├── exp_4_large_eigenvalue_scaling.py
│   ├── exp_5_kerr_n3_quadratic.py
│   ├── exp_6_kerr_n3_quartic.py
│   ├── exp_7_kerr_n4_quartic.py
│   ├── exp_8_kerr_n4_critical.py
│   └── exp_9_kerr_sweep.py
├── tests/         # pytest test suite (138 tests)
├── results/       # PNG figures + RESULTS.md summary
├── run_all.py     # Runs every experiment end-to-end
└── README.md
```

## Quick Start

```bash
# Install dependencies (all pre-installed in the project environment)
pip install numpy scipy matplotlib

# Run all 9 experiments (generates results/ artifacts)
python run_all.py

# Run test suite
pytest tests/ -v
```

## Experiment Summary

| Exp | Figure | Description |
|-----|--------|-------------|
| 1 | Fig. 1 | Parity-dependent dynamics of ⟨â†â⟩(r) for n∈{1–6} |
| 2 | Fig. 2 | Spectral structure near zero and power-law scaling γ |
| 3 | Figs. 4–5 | Smallest-eigenvalue convergence and asymptotic E₀ |
| 4 | Fig. 6 | Large-eigenvalue power-law E∝Nᵅ with α≈n/2 |
| 5 | Fig. 3 | Quadratic Kerr regularization of n=3 squeezing |
| 6 | Fig. 8 | Quartic Kerr regularization of n=3 squeezing |
| 7 | Fig. 9 | Quartic Kerr regularization of n=4 squeezing |
| 8 | Fig. 10 | Critical K=2 phase transition for n=4 quadratic Kerr |
| 9 | Fig. 11 | Kerr parameter sweep at fixed N=1000 |

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for quantitative findings,
fitted exponents, and reproduction of key numerical values from the paper.
