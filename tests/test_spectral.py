"""
Tests for src/spectral.py.

Covers:
  - compute_eigenvalues: shape, ascending order, real values, spectrum symmetry
  - get_positive_eigenvalues: correct count for even/odd N
  - get_k_smallest_positive: shape, ordering
  - fit_power_law_vs_index: γ predictions for n=1..4
  - fit_asymptotic_value: E₀ predictions for n=3,4; E₀=0 for n=1,2
  - fit_large_eigenvalue_scaling: α ≈ n/2 predictions
  - extract_spectral_positions: index correctness
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la

from src.spectral import (
    compute_eigenvalues,
    compute_eigenvalues_with_vectors,
    get_positive_eigenvalues,
    get_k_smallest_positive,
    fit_power_law_vs_index,
    fit_asymptotic_value,
    fit_large_eigenvalue_scaling,
    extract_spectral_positions,
)
from src.hamiltonian import build_hamiltonian_dense


# ---------------------------------------------------------------------------
# compute_eigenvalues
# ---------------------------------------------------------------------------

class TestComputeEigenvalues:
    def test_shape(self):
        eigs = compute_eigenvalues(3, 50)
        assert eigs.shape == (50,)

    def test_real_dtype(self):
        eigs = compute_eigenvalues(3, 50)
        assert np.issubdtype(eigs.dtype, np.floating)

    def test_sorted_ascending(self):
        eigs = compute_eigenvalues(3, 50)
        assert np.all(np.diff(eigs) >= 0), "Eigenvalues not sorted ascending"

    def test_spectrum_symmetry(self):
        """Eigenvalues must be symmetric about zero for all n."""
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 50)
            np.testing.assert_allclose(eigs, -eigs[::-1], atol=1e-8,
                                       err_msg=f"Spectrum not symmetric for n={n}")

    def test_agrees_with_dense_eigh(self):
        """Tridiagonal eigenvalues must agree with dense eigh eigenvalues."""
        for n in [1, 2, 3]:
            N = 20
            eigs_tri   = compute_eigenvalues(n, N)
            H_dense    = build_hamiltonian_dense(n, N)
            eigs_dense = np.sort(la.eigh(H_dense, eigvals_only=True))
            np.testing.assert_allclose(eigs_tri, eigs_dense, atol=1e-8,
                                       err_msg=f"Eigenvalue mismatch for n={n}")

    def test_odd_N_has_zero_eigenvalue(self):
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 21)
            n_zero = int(np.sum(np.abs(eigs) < 1e-8))
            assert n_zero >= 1, f"No zero eigenvalue for odd N, n={n}"

    def test_even_N_no_zero_eigenvalue(self):
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 20)
            n_zero = int(np.sum(np.abs(eigs) < 1e-8))
            assert n_zero == 0, f"Zero eigenvalue present for even N, n={n}"


# ---------------------------------------------------------------------------
# get_positive_eigenvalues
# ---------------------------------------------------------------------------

class TestGetPositiveEigenvalues:
    def test_even_N_count(self):
        """For even N, exactly N/2 positive eigenvalues."""
        N = 50
        eigs = compute_eigenvalues(3, N)
        pos  = get_positive_eigenvalues(eigs)
        assert len(pos) == N // 2, f"Expected {N//2}, got {len(pos)}"

    def test_odd_N_count(self):
        """For odd N, exactly (N-1)/2 positive eigenvalues (zero excluded)."""
        N = 51
        eigs = compute_eigenvalues(3, N)
        pos  = get_positive_eigenvalues(eigs)
        assert len(pos) == (N - 1) // 2, f"Expected {(N-1)//2}, got {len(pos)}"

    def test_all_positive(self):
        eigs = compute_eigenvalues(3, 50)
        pos  = get_positive_eigenvalues(eigs)
        assert np.all(pos > 0)

    def test_sorted_ascending(self):
        eigs = compute_eigenvalues(3, 50)
        pos  = get_positive_eigenvalues(eigs)
        assert np.all(np.diff(pos) > 0)


# ---------------------------------------------------------------------------
# get_k_smallest_positive
# ---------------------------------------------------------------------------

class TestGetKSmallestPositive:
    def test_k_elements_returned(self):
        k_small = get_k_smallest_positive(3, 50, k=10)
        assert len(k_small) == 10

    def test_values_positive_and_sorted(self):
        k_small = get_k_smallest_positive(3, 50, k=5)
        assert np.all(k_small > 0)
        assert np.all(np.diff(k_small) > 0)

    def test_k_larger_than_available(self):
        """k=10 with N=10 (only 5 positive eigenvalues for even N)."""
        k_small = get_k_smallest_positive(3, 10, k=10)
        assert len(k_small) == 5


# ---------------------------------------------------------------------------
# fit_power_law_vs_index
# ---------------------------------------------------------------------------

class TestFitPowerLawVsIndex:
    """The predicted gamma values for n=1..4."""

    PREDICTED_GAMMA = {1: 1.001, 2: 1.217, 3: 1.590, 4: 2.035}

    @pytest.mark.parametrize("n,gamma_pred,tol", [
        (1, 1.001, 0.05),
        (2, 1.217, 0.05),
        (3, 1.590, 0.05),
        (4, 2.035, 0.08),
    ])
    def test_gamma_n_value(self, n: int, gamma_pred: float, tol: float):
        # Odd N=1001: zero eigenvalue is isolated and excluded by get_positive_eigenvalues,
        # so pos[0..19] are the true j=1..20 eigenvalues matching paper predictions.
        N = 1001
        eigs = compute_eigenvalues(n, N)
        pos  = get_positive_eigenvalues(eigs)
        fit  = fit_power_law_vs_index(pos, j_start=1, j_end=20)
        gamma = fit["gamma"]
        assert abs(gamma - gamma_pred) < tol, \
            f"n={n}: γ={gamma:.3f}, expected ≈{gamma_pred:.3f} ±{tol}"

    def test_r_squared_high_for_n34(self):
        """Power-law fits for n=3,4 should have R² > 0.99.

        Uses odd N=1001 so pos[0..19] map cleanly to j=1..20, giving the
        tight power-law fit that n=3,4 exhibit in the paper.
        """
        for n in [3, 4]:
            eigs = compute_eigenvalues(n, 1001)
            pos  = get_positive_eigenvalues(eigs)
            fit  = fit_power_law_vs_index(pos, j_start=1, j_end=20)
            assert fit["r_squared"] > 0.99, \
                f"n={n}: R²={fit['r_squared']:.4f} < 0.99"

    def test_alpha_positive(self):
        """Coefficient α must be positive."""
        eigs = compute_eigenvalues(3, 1000)
        pos  = get_positive_eigenvalues(eigs)
        fit  = fit_power_law_vs_index(pos, j_start=1, j_end=20)
        assert fit["alpha"] > 0

    def test_gamma_in_bounds(self):
        """γ should be between 0.9 and 3 for all n ∈ {1..4}.

        Uses odd N=1001 so the zero eigenvalue is present and excluded by
        get_positive_eigenvalues, leaving pos[0..19] = j=1..20 eigenvalues.
        """
        for n in [1, 2, 3, 4]:
            eigs = compute_eigenvalues(n, 1001)
            pos  = get_positive_eigenvalues(eigs)
            fit  = fit_power_law_vs_index(pos, j_start=1, j_end=20)
            assert 0.9 < fit["gamma"] < 3.0, f"n={n}: γ={fit['gamma']:.3f} out of range"


# ---------------------------------------------------------------------------
# fit_asymptotic_value
# ---------------------------------------------------------------------------

class TestFitAsymptoticValue:
    EVEN_N_LIST = [1000, 1200, 1500, 2000, 2500, 3000]

    def _compute_e_mins(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        N_arr   = np.array(self.EVEN_N_LIST, dtype=float)
        E_mins  = np.array([
            get_k_smallest_positive(n, N, k=1)[0]
            for N in self.EVEN_N_LIST
        ])
        return N_arr, E_mins

    @pytest.mark.parametrize("n,E0_pred,tol", [
        (3, 1.764, 0.1),
        (4, 4.281615, 0.3),
    ])
    def test_E0_converges_n34(self, n: int, E0_pred: float, tol: float):
        N_arr, E_mins = self._compute_e_mins(n)
        fit = fit_asymptotic_value(N_arr, E_mins)
        E0  = fit["E0"]
        assert abs(E0 - E0_pred) < tol, \
            f"n={n}: E₀={E0:.4f}, expected ≈{E0_pred:.4f} ±{tol}"
        assert E0 > 0.5, f"n={n}: E₀ should be positive, got {E0:.4f}"

    @pytest.mark.parametrize("n", [1, 2])
    def test_E0_approaches_zero_n12(self, n: int):
        N_arr, E_mins = self._compute_e_mins(n)
        fit = fit_asymptotic_value(N_arr, E_mins)
        # For n=1,2 E₀ should be essentially 0 (E_min → 0 as N → ∞)
        # The fitted E₀ may be small but method should be "direct_loglog"
        assert fit["E0"] < 0.5, f"n={n}: E₀={fit['E0']:.4f} expected ~0"

    def test_beta_positive(self):
        """Convergence exponent β must be positive for all n."""
        for n in [1, 2, 3, 4]:
            N_arr, E_mins = self._compute_e_mins(n)
            fit = fit_asymptotic_value(N_arr, E_mins)
            assert fit["beta"] > 0, f"n={n}: β={fit['beta']:.4f} must be > 0"


# ---------------------------------------------------------------------------
# fit_large_eigenvalue_scaling
# ---------------------------------------------------------------------------

class TestFitLargeEigenvalueScaling:
    EVEN_N_LIST = [1000, 1500, 2000, 3000, 5000]
    PREDICTED_ALPHA = {1: 0.51, 2: 1.01, 3: 1.51, 4: 2.01}

    def _compute_e_max(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        N_arr = np.array(self.EVEN_N_LIST, dtype=float)
        E_max = np.array([
            compute_eigenvalues(n, N)[-1]
            for N in self.EVEN_N_LIST
        ])
        return N_arr, E_max

    @pytest.mark.parametrize("n,alpha_pred,tol", [
        (1, 0.51, 0.1),
        (2, 1.01, 0.1),
        (3, 1.51, 0.1),
        (4, 2.01, 0.1),
    ])
    def test_alpha_n_value(self, n: int, alpha_pred: float, tol: float):
        N_arr, E_max = self._compute_e_max(n)
        fit = fit_large_eigenvalue_scaling(N_arr, E_max)
        alpha = fit["alpha"]
        assert abs(alpha - alpha_pred) < tol, \
            f"n={n}: α={alpha:.3f}, expected ≈{alpha_pred:.3f} ±{tol}"

    def test_r_squared_high(self):
        """Log-log fit R² > 0.999 for all n."""
        for n in [1, 2, 3, 4]:
            N_arr, E_max = self._compute_e_max(n)
            fit = fit_large_eigenvalue_scaling(N_arr, E_max)
            assert fit["r_squared"] > 0.999, \
                f"n={n}: R²={fit['r_squared']:.5f} < 0.999"

    def test_C_positive(self):
        for n in [1, 2, 3]:
            N_arr, E_max = self._compute_e_max(n)
            fit = fit_large_eigenvalue_scaling(N_arr, E_max)
            assert fit["C"] > 0


# ---------------------------------------------------------------------------
# extract_spectral_positions
# ---------------------------------------------------------------------------

class TestExtractSpectralPositions:
    def test_keys_present(self):
        eigs = compute_eigenvalues(2, 100)
        pos_dict = extract_spectral_positions(eigs, 100)
        assert set(pos_dict.keys()) == {"max", "upper_q", "mid_plus"}

    def test_max_is_largest(self):
        eigs = compute_eigenvalues(2, 100)
        pos_dict = extract_spectral_positions(eigs, 100)
        assert pos_dict["max"] == pytest.approx(eigs[-1])

    def test_mid_plus_is_positive(self):
        """idx=11·N/20 is in the upper half → eigenvalue should be positive."""
        N = 100
        eigs = compute_eigenvalues(2, N)
        pos_dict = extract_spectral_positions(eigs, N)
        assert pos_dict["mid_plus"] >= 0

    def test_ordering(self):
        """max ≥ upper_q ≥ mid_plus."""
        N = 100
        eigs = compute_eigenvalues(3, N)
        pos_dict = extract_spectral_positions(eigs, N)
        assert pos_dict["max"] >= pos_dict["upper_q"] >= pos_dict["mid_plus"]


# ---------------------------------------------------------------------------
# compute_eigenvalues_with_vectors
# ---------------------------------------------------------------------------

class TestComputeEigenvaluesWithVectors:
    def test_shapes(self):
        N = 20
        eigs, V = compute_eigenvalues_with_vectors(3, N)
        assert eigs.shape == (N,)
        assert V.shape == (N, N)

    def test_eigenvalues_agree(self):
        n, N = 3, 20
        eigs_only = compute_eigenvalues(n, N)
        eigs_vec, _ = compute_eigenvalues_with_vectors(n, N)
        np.testing.assert_allclose(
            np.sort(eigs_only), np.sort(eigs_vec), atol=1e-10
        )
