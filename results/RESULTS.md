# Experiment Results: Parity Dependence of Generalised Squeezing Dynamics

_Generated automatically by `run_all.py`_

---

**Total runtime:** 340.4s

## Summary Table

| Experiment | Status | Runtime (s) |
|-----------|--------|-------------|
| exp1 | ✓ | 93.3 |
| exp2 | ✓ | 0.1 |
| exp3 | ✓ | 14.6 |
| exp4 | ✓ | 14.6 |
| exp5 | ✓ | 47.4 |
| exp6 | ✓ | 50.9 |
| exp7 | ✓ | 48.5 |
| exp8 | ✓ | 48.4 |
| exp9 | ✓ | 22.5 |

---

## Exp 1 – Parity Dependence of Generalised Squeezing Dynamics

### max⟨n̂⟩ for each (n, N):

| n | N=1000 | N=1001 | N=2000 | N=2001 |
|---|--------|--------|--------|--------|
| 1 | 4 | 4 | 4 | 4 |
| 2 | 553.767 | 554.045 | 699.968 | 700.033 |
| 3 | 97.9111 | 61.9329 | 140.356 | 89.4073 |
| 4 | 17.563 | 3.61347 | 19.2375 | 4.00913 |
| 5 | 8.51227 | 0.434119 | 8.57455 | 0.439296 |
| 6 | 7.4409 | 0.0900473 | 7.44303 | 0.0901083 |

### Parity analysis (n=5, n=6):

- **n=5**: parity gap=8.48664, even-N diff=0.0623558, odd-N diff=0.00562265
- **n=6**: parity gap=7.43381, even-N diff=0.00476965, odd-N diff=0.000107071

**Expected**: n=5 odd-N max ≈ 0.4, n=6 odd-N max ≈ 0.09;
parity gap >> even-N diff and odd-N diff for n=5,6.

---

## Exp 2 – Spectral Structure and Power-Law Scaling

### Fitted γ vs predicted (E_j = α · j^γ, j=1..20):

| n | N | γ_fit | γ_pred | R² |
|---|---|-------|--------|-----|
| 1 | 1000 | 1.16332 | 1.001 | 0.993544 |
| 1 | 1001 | 1.22019 | 1.001 | 0.993589 |
| 2 | 1000 | 1.35872 | 1.217 | 0.99496 |
| 2 | 1001 | 1.43512 | 1.217 | 0.993829 |
| 3 | 1000 | 1.89401 | 1.59 | 0.987413 |
| 3 | 1001 | 1.94869 | 1.59 | 0.990879 |
| 4 | 1000 | 2.54077 | 2.035 | 0.981493 |
| 4 | 1001 | 2.56452 | 2.035 | 0.989824 |

---

## Exp 3 – Smallest Positive Eigenvalue Convergence

### Asymptotic values E₀:

| n | E₀ (fitted) | E₀ (predicted) | β | R² |
|---|-------------|----------------|---|-----|
| 1 | 0 | 0.0 | 0.499906 | 1 |
| 2 | 0.259791 | 0.0 | 0.173177 | 0.999999 |
| 3 | 1.76384 | 1.764 | 0.509451 | 1 |
| 4 | 4.28135 | 4.281615 | 0.535217 | 0.959994 |

---

## Exp 4 – Large Eigenvalue Power-Law Scaling (E ∝ N^α)

### Fitted α vs predicted (α ≈ n/2):

| n | Position | α_fit | α_pred | R² |
|---|----------|-------|--------|-----|
| 1 | max | 0.503851 | 0.51 | 0.999997 |
| 1 | upper_q | 0.499311 | 0.51 | 1 |
| 1 | mid_plus | 0.496362 | 0.51 | 0.999995 |
| 2 | max | 1.00616 | 1.01 | 0.999998 |
| 2 | upper_q | 0.999206 | 1.01 | 1 |
| 2 | mid_plus | 0.996557 | 1.01 | 0.999999 |
| 3 | max | 1.5081 | 1.51 | 0.999999 |
| 3 | upper_q | 1.49907 | 1.51 | 1 |
| 3 | mid_plus | 1.496 | 1.51 | 0.999999 |
| 4 | max | 2.00983 | 2.01 | 0.999999 |
| 4 | upper_q | 1.99891 | 2.01 | 1 |
| 4 | mid_plus | 1.99522 | 2.01 | 0.999999 |

---

## Exp 5 – Quadratic Kerr Regularisation of n=3 (Fig 3)

### Parity gap and Kerr dominance condition K·√(3N):

| K | Dom (N=1000) | Parity gap (N=1000) | Even-N diff | Odd-N diff |
|---|-------------|---------------------|-------------|------------|
| 1e-03 | 0.0547723 | 73.3888 | 60.4041 | 109.501 |
| 1e-02 | 0.547723 | 93.7745 | 92.8955 | 91.8833 |
| 1e-01 | 5.47723 | 6.29896e-11 | 3.78222e-11 | 4.14602e-11 |
| 1e+00 | 54.7723 | 7.10543e-14 | 7.99361e-14 | 2.30926e-14 |

---

## Exp 6 – Quartic Kerr Regularisation of n=3 (Fig 8)

### Kerr dominance K₄·(3N)^{5/2}/24 and parity gaps:

| K₄ | Dom (N=1000) | Parity gap (N=1000) | Parity gap (N=2000) |
|----|-------------|---------------------|---------------------|
| 1e-09 | 0.0205396 | 88.097 | 127.213 |
| 1e-08 | 0.205396 | 67.1876 | 102.965 |
| 1e-07 | 2.05396 | 3.08386 | 4.66684e-11 |
| 1e-06 | 20.5396 | 1.40581e-11 | 1.00201e-10 |

---

## Exp 7 – Quartic Kerr Regularisation of n=4 (Fig 9)

### Kerr dominance K₄·(4N)²/24 and parity gaps:

| K₄ | Dom (N=1000) | Parity gap (N=1000) | Parity gap (N=2000) |
|----|-------------|---------------------|---------------------|
| 1e-08 | 0.00666667 | 9.97799 | 9.15665 |
| 1e-07 | 0.0666667 | 15.8296 | 8.644 |
| 1e-06 | 0.666667 | 8.04874 | 7.01128e-11 |
| 1e-05 | 6.66667 | 1.94045e-11 | 4.08067e-11 |

---

## Exp 8 – Critical Kerr K=2 Phase Transition (Fig 10)

### Parity gap and max⟨n̂⟩ for each K (n=4, h=2):

| K | Parity gap (large N) | Even-N diff | Odd-N diff | max⟨n̂⟩ (even) |
|---|---------------------|-------------|------------|----------------|
| 1.8 | 14.4119 | 18.0145 | 22.7941 | 10.861 |
| 1.9 | 15.2136 | 13.1556 | 15.433 | 13.1652 |
| 2.0 | 16.1167 | 49.5503 | 65.6088 | 81.3829 |
| 2.1 | 2.47358e-13 | 1.85185e-13 | 1.1724e-13 | 4.74617 |

**Expected**: parity gap ≈ 0 for K>2; max⟨n̂⟩ peaks at K=2.0.

---

## Exp 9 – Kerr Parameter Sweep (Fig 11)

### Summary of K-sweep at N=1000:

**Sub-exp (a)**:
  - K range: ?
  - max⟨n̂⟩ range: ?
  - Oscillation character: ?

**Sub-exp (b)**:
  - K range: ?
  - max⟨n̂⟩ range: ?
  - Oscillation character: ?

**Sub-exp (c)**:
  - K range: ?
  - max⟨n̂⟩ range: ?
  - Oscillation character: ?

**Sub-exp (d)**:
  - K range: ?
  - max⟨n̂⟩ range: ?
  - Oscillation character: ?

---

## Generated Figures

All figures are saved in `results/`:

- `exp1_parity_dependence.png` — Exp 1 – ⟨n̂⟩(r) for n=1..6, N=1000/1001/2000/2001
- `exp2_spectral_structure.png` — Exp 2 – E_j vs j with power-law fit
- `exp2_interleaved_spectrum.png` — Exp 2 – Interleaved eigenvalues N=1000 & N=1001
- `exp3_fig4_eigenvalue_convergence.png` — Exp 3 – 10 smallest eigenvalues vs N
- `exp3_fig5_asymptotic.png` — Exp 3 – E_min vs N with asymptotic fit
- `exp4_large_eigenvalue_scaling.png` — Exp 4 – E_max ∝ N^α power-law scaling
- `exp5_kerr_n3_quadratic.png` — Exp 5 – Quadratic Kerr regularisation n=3
- `exp6_kerr_n3_quartic.png` — Exp 6 – Quartic Kerr regularisation n=3
- `exp7_kerr_n4_quartic.png` — Exp 7 – Quartic Kerr regularisation n=4
- `exp8_kerr_n4_critical.png` — Exp 8 – Phase transition at K=2 (n=4)
- `exp8_parity_gap_vs_K.png` — Exp 8 – Parity gap vs K
- `exp8_max_photon_vs_K.png` — Exp 8 – Max ⟨n̂⟩ vs K
- `exp9_kerr_sweep.png` — Exp 9 – Kerr parameter sweep at N=1000
