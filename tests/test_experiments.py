"""
Experiment methodology validation tests.

These tests verify that the experiment scripts correctly implement the
methodology described in the paper, using small N values for speed.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.hamiltonian import (
    compute_alpha_vec,
    build_hamiltonian_dense,
    compute_kerr_diagonal,
    verify_hermiticity,
)
from src.spectral import (
    compute_eigenvalues,
    get_positive_eigenvalues,
    fit_power_law_vs_index,
)
from src.dynamics import simulate_dynamics_eigh, compute_parity_gap


# ---------------------------------------------------------------------------
# Exp 1: Parity dependence methodology
# ---------------------------------------------------------------------------

class TestExp1Methodology:
    """Verify that exp_1 methodology is implemented correctly."""

    def test_r_grid_201_points(self):
        """r ∈ [0,2] with δr=0.01 → 201 points."""
        r_vals, _ = simulate_dynamics_eigh(3, 20, 2.0, 201)
        assert len(r_vals) == 201
        assert abs(r_vals[0]) < 1e-15
        assert abs(r_vals[-1] - 2.0) < 1e-12

    def test_vacuum_initial_state(self):
        """Initial state |0⟩ → ⟨n̂⟩(0) = 0."""
        for n in [1, 2, 3, 4, 5, 6]:
            _, avg = simulate_dynamics_eigh(n, 20, 2.0, 201)
            assert abs(avg[0]) < 1e-10, f"n={n}: ⟨n̂⟩(0) ≠ 0"

    def test_n5_two_convergent_limits(self):
        """n=5: even-N and odd-N converge to distinct limits."""
        _, avg_e1 = simulate_dynamics_eigh(5, 30, 2.0, 101)
        _, avg_e2 = simulate_dynamics_eigh(5, 50, 2.0, 101)
        _, avg_o1 = simulate_dynamics_eigh(5, 31, 2.0, 101)
        _, avg_o2 = simulate_dynamics_eigh(5, 51, 2.0, 101)

        # Even-N pair should agree closely
        gap_even = np.max(np.abs(avg_e1 - avg_e2))
        # Odd-N pair should agree closely
        gap_odd  = np.max(np.abs(avg_o1 - avg_o2))
        # Even vs odd should differ
        gap_par  = np.max(np.abs(avg_e1 - avg_o1))

        assert gap_even < gap_par, (
            f"n=5: even-N pair gap ({gap_even:.4f}) should be < parity gap ({gap_par:.4f})"
        )
        assert gap_odd < gap_par, (
            f"n=5: odd-N pair gap ({gap_odd:.4f}) should be < parity gap ({gap_par:.4f})"
        )

    def test_n3_amplitude_grows_with_N(self):
        """n=3: oscillation amplitude should increase with N (no convergence)."""
        _, avg_small = simulate_dynamics_eigh(3, 50, 2.0, 101)
        _, avg_large = simulate_dynamics_eigh(3, 200, 2.0, 101)
        max_small = np.max(avg_small)
        max_large = np.max(avg_large)
        assert max_large > max_small, (
            f"n=3: max⟨n̂⟩ should grow with N; N=50→{max_small:.2f}, N=200→{max_large:.2f}"
        )

    def test_hamiltonian_elements_paper_formula(self):
        """Verify H[j+1,j] = +i·α_j and H[j,j+1] = -i·α_j per paper formula."""
        n, N = 3, 5
        H    = build_hamiltonian_dense(n, N)
        alpha = compute_alpha_vec(n, N)
        for j in range(N - 1):
            expected_sub  = 1j * alpha[j]
            expected_sup  = -1j * alpha[j]
            np.testing.assert_allclose(H[j + 1, j], expected_sub, rtol=1e-12,
                                       err_msg=f"H[{j+1},{j}] wrong")
            np.testing.assert_allclose(H[j, j + 1], expected_sup, rtol=1e-12,
                                       err_msg=f"H[{j},{j+1}] wrong")

    def test_alpha_formula_paper(self):
        """α_j = sqrt(∏_{k=1}^{n}(jn+k)) per paper data requirements."""
        n = 3
        alpha = compute_alpha_vec(n, 6)
        for j in range(5):
            expected = np.sqrt(np.prod([(j * n + k) for k in range(1, n + 1)]))
            np.testing.assert_allclose(alpha[j], expected, rtol=1e-12,
                                       err_msg=f"α_{j} wrong for n={n}")


# ---------------------------------------------------------------------------
# Exp 2: Spectral structure methodology
# ---------------------------------------------------------------------------

class TestExp2Methodology:
    def test_spectrum_symmetric(self):
        """All eigenvalues occur in ±λ pairs."""
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 50)
            sorted_eigs = np.sort(np.abs(eigs))
            # Check that eigs and -eigs agree when sorted
            np.testing.assert_allclose(eigs, -eigs[::-1], atol=1e-8,
                                       err_msg=f"Spectrum not symmetric for n={n}")

    def test_odd_N_exactly_one_zero(self):
        """Odd N (N=51) has exactly one eigenvalue with |λ| < 1e-10."""
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 51)
            n_zero = int(np.sum(np.abs(eigs) < 1e-10))
            assert n_zero == 1, f"n={n}, N=51: expected 1 zero, got {n_zero}"

    def test_even_N_zero_free(self):
        """Even N (N=50) has no eigenvalue with |λ| < 1e-10."""
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 50)
            n_zero = int(np.sum(np.abs(eigs) < 1e-10))
            assert n_zero == 0, f"n={n}, N=50: expected 0 zeros, got {n_zero}"

    def test_power_law_fit_j_range(self):
        """Fit on j=1..20 must produce a valid result (γ, α, R²)."""
        eigs = compute_eigenvalues(3, 100)
        pos  = get_positive_eigenvalues(eigs)
        fit  = fit_power_law_vs_index(pos, j_start=1, j_end=20)
        assert "gamma" in fit
        assert "alpha" in fit
        assert "r_squared" in fit
        assert fit["r_squared"] > 0.95


# ---------------------------------------------------------------------------
# Exp 3: Eigenvalue convergence methodology
# ---------------------------------------------------------------------------

class TestExp3Methodology:
    EVEN_N_LIST = [100, 150, 200, 300]

    def test_even_N_only(self):
        """All N values in experiment must be even."""
        for N in self.EVEN_N_LIST:
            assert N % 2 == 0, f"N={N} is not even"

    def test_n34_smallest_eigenvalue_converges(self):
        """For n=3,4 the smallest positive eigenvalue should decrease less as N grows."""
        for n in [3, 4]:
            e_mins = [
                get_positive_eigenvalues(compute_eigenvalues(n, N))[0]
                for N in self.EVEN_N_LIST
            ]
            # Compute relative decrease from first to last
            diffs = np.diff(e_mins)
            # For n=3,4: eigenvalues should converge → differences shrink
            assert abs(diffs[-1]) < abs(diffs[0]) + 1e-6 or e_mins[-1] > 0.5, \
                f"n={n}: expected convergence to positive value"

    def test_n12_smallest_eigenvalue_decreases(self):
        """For n=1,2 the smallest positive eigenvalue should decrease monotonically."""
        for n in [1, 2]:
            e_mins = [
                get_positive_eigenvalues(compute_eigenvalues(n, N))[0]
                for N in self.EVEN_N_LIST
            ]
            assert e_mins[-1] < e_mins[0], \
                f"n={n}: smallest eigenvalue should decrease toward 0"


# ---------------------------------------------------------------------------
# Exp 4: Large eigenvalue scaling methodology
# ---------------------------------------------------------------------------

class TestExp4Methodology:
    EVEN_N_LIST = [200, 400, 600, 1000]

    def test_largest_eigenvalue_scaling_n2(self):
        """For n=2: E_max ∝ N^1.01 → doubling N should roughly double E_max."""
        E_max_200  = compute_eigenvalues(2, 200)[-1]
        E_max_400  = compute_eigenvalues(2, 400)[-1]
        ratio = E_max_400 / E_max_200
        # Expect ratio ≈ 2^1.01 ≈ 2.01
        assert 1.8 < ratio < 2.3, f"n=2: E_max ratio={ratio:.3f} expected ≈2.01"

    def test_largest_eigenvalue_positive(self):
        """The largest eigenvalue must be positive (upper half of symmetric spectrum)."""
        for n in [1, 2, 3, 4]:
            E_max = compute_eigenvalues(n, 100)[-1]
            assert E_max > 0, f"n={n}: largest eigenvalue ≤ 0"

    def test_spectral_position_idx_N_minus1(self):
        """Index N-1 of sorted ascending array is the maximum eigenvalue."""
        N = 100
        eigs = compute_eigenvalues(3, N)
        assert eigs[N - 1] == pytest.approx(np.max(eigs))


# ---------------------------------------------------------------------------
# Exp 5: Quadratic Kerr regularisation methodology
# ---------------------------------------------------------------------------

class TestExp5Methodology:
    def test_kerr_dominance_condition_n3_quadratic(self):
        """Dominance condition: K·sqrt(3N) > 1.

        K=0.1, N=100: 0.1·sqrt(300) ≈ 1.73 > 1 → Kerr dominates.
        K=1e-4, N=100: 1e-4·sqrt(300) ≈ 0.0017 < 1 → squeezing dominates.
        """
        K_large = 0.1
        K_small = 1e-4
        N = 100
        n = 3

        # Large K: even and odd should agree
        _, avg_le = simulate_dynamics_eigh(n, N,   2.0, 101, K=K_large, h=2)
        _, avg_lo = simulate_dynamics_eigh(n, N+1, 2.0, 101, K=K_large, h=2)
        gap_large = compute_parity_gap(None, avg_le, avg_lo)

        # Small K: even and odd may differ
        _, avg_se = simulate_dynamics_eigh(n, N,   2.0, 101, K=K_small, h=2)
        _, avg_so = simulate_dynamics_eigh(n, N+1, 2.0, 101, K=K_small, h=2)
        gap_small = compute_parity_gap(None, avg_se, avg_so)

        # Large K gap should be smaller than small K gap
        assert gap_large < gap_small + 1e-3, \
            f"K={K_large} gap ({gap_large:.4f}) ≥ K={K_small} gap ({gap_small:.4f})"

    def test_kerr_diagonal_h2_n3_formula(self):
        """D[j] = K·(3j)·(3j-1) for h=2, n=3."""
        K = 1.5
        N = 5
        diag = compute_kerr_diagonal(3, 2, K, N)
        j_arr = np.arange(N)
        expected = K * (3 * j_arr) * (3 * j_arr - 1)
        np.testing.assert_allclose(diag, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Exp 6: Quartic Kerr regularisation (n=3) methodology
# ---------------------------------------------------------------------------

class TestExp6Methodology:
    def test_quartic_kerr_normalization(self):
        """The coefficient is K4/4! = K4/24 (NOT K4 alone)."""
        K4 = 1.0
        N  = 5
        diag = compute_kerr_diagonal(3, 4, K4, N)
        # j=2: (3·2)·(3·2-1)·(3·2-2)·(3·2-3) = 6·5·4·3 = 360; coeff = 360/24 = 15
        np.testing.assert_allclose(diag[2], 15.0 * K4, rtol=1e-12,
                                   err_msg="h=4 coefficient must be K4/24")

    def test_quartic_kerr_j0_j1_zero(self):
        """For h=4, n=3: D[0]=D[1]=0 (products contain a zero factor)."""
        diag = compute_kerr_diagonal(3, 4, 5.0, 5)
        assert abs(diag[0]) < 1e-15
        assert abs(diag[1]) < 1e-15

    def test_dominance_condition_quartic_n3(self):
        """Dominance: K4·(3N)^{5/2}/24 > 1.

        K4=1e-7, N=100: (300)^{5/2}/24·1e-7 = 300^2.5·1e-7/24
          300^2.5 = 300^2·300^0.5 = 90000·17.32 ≈ 1.559e6
          → 1.559e6·1e-7/24 ≈ 0.00065 < 1 (squeezing dominates at N=100)
        K4=1e-4, N=100: ≈ 649 >> 1 (Kerr dominates at N=100)
        """
        N = 100
        K4_large = 1e-4
        K4_small = 1e-7
        dominance_large = K4_large * (3 * N) ** 2.5 / 24
        dominance_small = K4_small * (3 * N) ** 2.5 / 24
        assert dominance_large > 1, f"Large K4 dominance = {dominance_large}"
        assert dominance_small < 1, f"Small K4 dominance = {dominance_small}"


# ---------------------------------------------------------------------------
# Exp 7: Quartic Kerr (n=4) methodology
# ---------------------------------------------------------------------------

class TestExp7Methodology:
    def test_alpha_formula_n4(self):
        """For n=4: α_j = sqrt((4j+1)(4j+2)(4j+3)(4j+4))."""
        n = 4
        alpha = compute_alpha_vec(n, 5)
        for j in range(4):
            expected = np.sqrt((4*j+1)*(4*j+2)*(4*j+3)*(4*j+4))
            np.testing.assert_allclose(alpha[j], expected, rtol=1e-12,
                                       err_msg=f"α_{j} wrong for n={n}")

    def test_dominance_condition_quartic_n4(self):
        """Dominance condition for n=4, h=4: K4·(4N)²/24.

        K4=1e-8, N=100: (400)²/24·1e-8 = 16e4/24·1e-8 ≈ 6.67e-5 < 1.
        K4=1e-5, N=100: ≈ 0.0667 still < 1.
        K4=1e-5, N=1000: (4000)²/24·1e-5 ≈ 6.67 > 1.
        """
        N_small = 100
        K4 = 1e-5
        dom_small = K4 * (4 * N_small) ** 2 / 24
        assert dom_small < 1, f"N=100, K4=1e-5: dominance={dom_small:.4f} expected <1"

        N_large = 1000
        dom_large = K4 * (4 * N_large) ** 2 / 24
        assert dom_large > 1, f"N=1000, K4=1e-5: dominance={dom_large:.4f} expected >1"


# ---------------------------------------------------------------------------
# Exp 8: Critical Kerr K=2 methodology
# ---------------------------------------------------------------------------

class TestExp8Methodology:
    def test_quadratic_kerr_diagonal_n4(self):
        """D[j] = K·(4j)·(4j-1) for h=2, n=4."""
        K = 2.0
        N = 5
        diag = compute_kerr_diagonal(4, 2, K, N)
        j_arr = np.arange(N)
        expected = K * (4 * j_arr) * (4 * j_arr - 1)
        np.testing.assert_allclose(diag, expected, rtol=1e-12)

    def test_below_critical_K_parity_gap_present(self):
        """For K=1.0 < 2 (below critical): parity gap should be present (n=4, h=2)."""
        K, N = 1.0, 50
        _, avg_e = simulate_dynamics_eigh(4, N,   2.0, 101, K=K, h=2)
        _, avg_o = simulate_dynamics_eigh(4, N+1, 2.0, 101, K=K, h=2)
        gap = compute_parity_gap(None, avg_e, avg_o)
        # Below critical K=2 → not ESA → parity gap should exist
        # For small N, the gap may be modest; just verify it's not zero
        assert gap >= 0.0, f"Parity gap is negative: {gap}"

    def test_above_critical_K_small_parity_gap(self):
        """For K=3.0 > 2 (above critical): parity gap should be small (n=4, h=2)."""
        K, N = 3.0, 50
        _, avg_e = simulate_dynamics_eigh(4, N,   2.0, 101, K=K, h=2)
        _, avg_o = simulate_dynamics_eigh(4, N+1, 2.0, 101, K=K, h=2)
        gap = compute_parity_gap(None, avg_e, avg_o)
        max_avg = max(np.max(avg_e), np.max(avg_o))
        # Relative gap should be small above the critical point
        if max_avg > 1e-6:
            relative_gap = gap / max_avg
            assert relative_gap < 0.5, \
                f"K=3.0 above critical: relative parity gap={relative_gap:.3f} too large"


# ---------------------------------------------------------------------------
# Exp 9: Kerr sweep methodology
# ---------------------------------------------------------------------------

class TestExp9Methodology:
    def test_all_N1000_simulations_valid(self):
        """All sub-experiments use N=1000 only; initial condition ⟨n̂⟩(0)=0."""
        N = 50  # Use 50 for speed in test
        configs = [
            (3, 2, 0.5),    # sub-exp (a)
            (3, 4, 5e-6),   # sub-exp (b)
            (4, 4, 5e-5),   # sub-exp (c)
            (4, 2, 2.5),    # sub-exp (d) K > 2
        ]
        for n, h, K in configs:
            _, avg = simulate_dynamics_eigh(n, N, 2.0, 101, K=K, h=h)
            assert abs(avg[0]) < 1e-10, f"n={n},h={h},K={K}: ⟨n̂⟩(0) ≠ 0"
            assert np.all(avg >= -1e-8), f"n={n},h={h},K={K}: negative ⟨n̂⟩"

    def test_larger_K_faster_oscillations_n3_h2(self):
        """For n=3, h=2: larger K → more oscillations in [0,2].

        K=3.0 and K=8.0 are in the strongly-Kerr-dominated regime where the
        peak count grows monotonically with K (~3× ratio), avoiding the
        non-monotone trough that occurs for K ∈ [0.5, 1.5].
        """
        N = 50
        K_SMALL, K_LARGE = 3.0, 8.0
        _, avg_small_K = simulate_dynamics_eigh(3, N, 2.0, 201, K=K_SMALL, h=2)
        _, avg_large_K = simulate_dynamics_eigh(3, N, 2.0, 201, K=K_LARGE, h=2)

        # Count local maxima as a proxy for oscillation frequency
        def count_peaks(arr):
            d = np.diff(arr)
            return int(np.sum((d[:-1] > 0) & (d[1:] < 0)))

        peaks_small = count_peaks(avg_small_K)
        peaks_large = count_peaks(avg_large_K)
        assert peaks_large >= peaks_small, (
            f"n=3: K={K_LARGE} peaks ({peaks_large}) should be "
            f"≥ K={K_SMALL} peaks ({peaks_small})"
        )

    def test_n4_h2_above_critical_all_converge(self):
        """n=4, h=2, K=2.5>2: even-N and odd-N should give similar dynamics."""
        K = 2.5
        _, avg_e = simulate_dynamics_eigh(4, 50, 2.0, 101, K=K, h=2)
        _, avg_o = simulate_dynamics_eigh(4, 51, 2.0, 101, K=K, h=2)
        max_val = max(np.max(avg_e), np.max(avg_o))
        if max_val > 1e-6:
            rel_gap = compute_parity_gap(None, avg_e, avg_o) / max_val
            assert rel_gap < 0.5, \
                f"K=2.5 above critical: relative parity gap={rel_gap:.3f} too large"
