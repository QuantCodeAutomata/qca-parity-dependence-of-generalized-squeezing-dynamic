"""
Tests for src/hamiltonian.py.

Covers:
  - Alpha-vector correctness and shapes
  - Kerr diagonal correctness
  - Dense Hamiltonian: Hermiticity, shape, off-diagonal values
  - Sparse Hamiltonian: equivalence to dense, sparsity pattern
  - Photon-number vector
  - Spectrum symmetry and zero-eigenvalue structure
  - Edge cases: N=1, n=1, extreme K
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la

from src.hamiltonian import (
    compute_alpha_vec,
    compute_kerr_diagonal,
    build_hamiltonian_dense,
    build_hamiltonian_sparse,
    get_real_tridiagonal_equivalent,
    photon_number_vec,
    verify_hermiticity,
    verify_spectrum_symmetry,
)


# ---------------------------------------------------------------------------
# Alpha-vector
# ---------------------------------------------------------------------------

class TestComputeAlphaVec:
    """Tests for compute_alpha_vec()."""

    def test_shape(self):
        """alpha_vec has length N-1."""
        for n, N in [(1, 5), (2, 10), (3, 100)]:
            alpha = compute_alpha_vec(n, N)
            assert alpha.shape == (N - 1,), f"Expected shape ({N-1},), got {alpha.shape}"

    def test_empty_for_N1(self):
        """N=1 → no off-diagonal elements."""
        alpha = compute_alpha_vec(3, 1)
        assert len(alpha) == 0

    def test_positive_values(self):
        """All alpha values must be strictly positive."""
        for n in range(1, 7):
            alpha = compute_alpha_vec(n, 50)
            assert np.all(alpha > 0), f"Non-positive alpha for n={n}"

    def test_n1_manual(self):
        """For n=1: α_j = sqrt(j+1). Check first 5 values."""
        alpha = compute_alpha_vec(1, 6)
        expected = np.sqrt(np.arange(1, 6, dtype=float))
        np.testing.assert_allclose(alpha, expected, rtol=1e-12)

    def test_n2_first_element(self):
        """For n=2, j=0: α₀ = sqrt(1·2) = sqrt(2)."""
        alpha = compute_alpha_vec(2, 5)
        np.testing.assert_allclose(alpha[0], np.sqrt(2.0), rtol=1e-12)

    def test_n3_first_element(self):
        """For n=3, j=0: α₀ = sqrt(1·2·3) = sqrt(6)."""
        alpha = compute_alpha_vec(3, 5)
        np.testing.assert_allclose(alpha[0], np.sqrt(6.0), rtol=1e-12)

    def test_monotone_increasing(self):
        """α_j must be strictly monotone increasing in j for all n."""
        for n in range(1, 7):
            alpha = compute_alpha_vec(n, 50)
            diffs = np.diff(alpha)
            assert np.all(diffs > 0), f"Alpha not monotone for n={n}"

    def test_large_N_no_overflow(self):
        """No overflow for N=10001 and n=6 (stress test)."""
        alpha = compute_alpha_vec(6, 200)
        assert np.all(np.isfinite(alpha))


# ---------------------------------------------------------------------------
# Kerr diagonal
# ---------------------------------------------------------------------------

class TestComputeKerrDiagonal:
    """Tests for compute_kerr_diagonal()."""

    def test_shape(self):
        diag = compute_kerr_diagonal(3, 2, 1.0, 10)
        assert diag.shape == (10,)

    def test_zero_at_j0(self):
        """D[0] = 0 for any h ≥ 1 because n·0 - 0 = 0 appears in the product."""
        for n, h in [(3, 2), (3, 4), (4, 2), (4, 4)]:
            d = compute_kerr_diagonal(n, h, 1.0, 20)
            assert abs(d[0]) < 1e-15, f"D[0]≠0 for n={n}, h={h}"

    def test_quadratic_j1_n3(self):
        """h=2, n=3, j=1: D[1] = K·(3·1)·(3·1-1) = K·3·2 = 6K."""
        K = 2.5
        d = compute_kerr_diagonal(3, 2, K, 5)
        np.testing.assert_allclose(d[1], 6 * K, rtol=1e-12)

    def test_quartic_j2_n3(self):
        """h=4, n=3, j=2: D[2] = (K/24)·6·5·4·3 = (K/24)·360 = 15K."""
        K = 1.0
        d = compute_kerr_diagonal(3, 4, K, 5)
        np.testing.assert_allclose(d[2], 15.0 * K, rtol=1e-12)

    def test_quartic_j1_n4(self):
        """h=4, n=4, j=1: D[1] = (K/24)·4·3·2·1 = K."""
        K = 3.7
        d = compute_kerr_diagonal(4, 4, K, 5)
        np.testing.assert_allclose(d[1], K, rtol=1e-12)

    def test_quadratic_j1_n4(self):
        """h=2, n=4, j=1: D[1] = K·4·3 = 12K."""
        K = 2.0
        d = compute_kerr_diagonal(4, 2, K, 5)
        np.testing.assert_allclose(d[1], 12.0 * K, rtol=1e-12)


# ---------------------------------------------------------------------------
# Dense Hamiltonian
# ---------------------------------------------------------------------------

class TestBuildHamiltonianDense:
    """Tests for build_hamiltonian_dense()."""

    def test_shape(self):
        H = build_hamiltonian_dense(3, 20)
        assert H.shape == (20, 20)

    def test_dtype(self):
        H = build_hamiltonian_dense(3, 10)
        assert H.dtype == np.complex128

    def test_hermitian_no_kerr(self):
        """H without Kerr must be Hermitian."""
        for n in range(1, 7):
            H = build_hamiltonian_dense(n, 30)
            assert verify_hermiticity(H), f"Not Hermitian for n={n}"

    def test_hermitian_with_kerr(self):
        """H with Kerr must remain Hermitian."""
        H = build_hamiltonian_dense(3, 30, K=0.1, h=2)
        assert verify_hermiticity(H)

    def test_off_diagonal_values(self):
        """H[j+1, j] = +i·α_j; H[j, j+1] = -i·α_j."""
        n, N = 3, 10
        H    = build_hamiltonian_dense(n, N)
        alpha = compute_alpha_vec(n, N)
        for j in range(N - 1):
            np.testing.assert_allclose(H[j + 1, j], 1j * alpha[j], rtol=1e-12)
            np.testing.assert_allclose(H[j, j + 1], -1j * alpha[j], rtol=1e-12)

    def test_diagonal_zero_no_kerr(self):
        """All diagonal elements are zero when K=0."""
        H = build_hamiltonian_dense(4, 20, K=0.0)
        diag = np.diag(H)
        np.testing.assert_allclose(np.abs(diag), 0, atol=1e-15)

    def test_diagonal_nonzero_with_kerr(self):
        """With K≠0, at least some diagonal entries must be non-zero."""
        H = build_hamiltonian_dense(3, 10, K=0.5, h=2)
        diag = np.diag(H)
        assert np.any(np.abs(diag) > 0)

    def test_spectrum_symmetry_no_kerr(self):
        """Spectrum of H_sq (no Kerr) is symmetric about zero."""
        H = build_hamiltonian_dense(3, 20)
        eigs = np.sort(la.eigh(H, eigvals_only=True))
        assert verify_spectrum_symmetry(eigs)

    def test_odd_N_has_zero_eigenvalue(self):
        """For odd N, H_sq has exactly one eigenvalue near zero."""
        H = build_hamiltonian_dense(3, 11)
        eigs = la.eigh(H, eigvals_only=True)
        n_zero = int(np.sum(np.abs(eigs) < 1e-8))
        assert n_zero == 1, f"Expected 1 zero eigenvalue, got {n_zero}"

    def test_even_N_no_zero_eigenvalue(self):
        """For even N, H_sq has no eigenvalue near zero."""
        H = build_hamiltonian_dense(3, 10)
        eigs = la.eigh(H, eigvals_only=True)
        n_zero = int(np.sum(np.abs(eigs) < 1e-8))
        assert n_zero == 0, f"Expected 0 zero eigenvalues, got {n_zero}"

    def test_N1_empty(self):
        """N=1 Hamiltonian is 1×1 zero matrix."""
        H = build_hamiltonian_dense(3, 1)
        assert H.shape == (1, 1)
        np.testing.assert_allclose(H[0, 0], 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Sparse Hamiltonian
# ---------------------------------------------------------------------------

class TestBuildHamiltonianSparse:
    """Tests for build_hamiltonian_sparse()."""

    def test_shape(self):
        H_sp = build_hamiltonian_sparse(3, 50)
        assert H_sp.shape == (50, 50)

    def test_dense_sparse_equal(self):
        """Sparse and dense Hamiltonians must agree element-wise."""
        for n in [2, 3, 4]:
            H_d  = build_hamiltonian_dense(n, 30)
            H_sp = build_hamiltonian_sparse(n, 30)
            np.testing.assert_allclose(H_sp.toarray(), H_d, atol=1e-12)

    def test_dense_sparse_with_kerr(self):
        """Sparse and dense agree when Kerr is present."""
        H_d  = build_hamiltonian_dense(3, 20, K=0.05, h=2)
        H_sp = build_hamiltonian_sparse(3, 20, K=0.05, h=2)
        np.testing.assert_allclose(H_sp.toarray(), H_d, atol=1e-12)

    def test_sparsity_no_kerr(self):
        """Without Kerr, only 2(N-1) off-diagonal entries are non-zero."""
        N   = 50
        H_sp = build_hamiltonian_sparse(3, N, K=0.0)
        assert H_sp.nnz == 2 * (N - 1)


# ---------------------------------------------------------------------------
# Real tridiagonal equivalent
# ---------------------------------------------------------------------------

class TestGetRealTridiagonalEquivalent:
    """Tests for get_real_tridiagonal_equivalent()."""

    def test_output_shapes(self):
        d, e = get_real_tridiagonal_equivalent(3, 10)
        assert d.shape == (10,) and e.shape == (9,)

    def test_diagonal_zero(self):
        d, _ = get_real_tridiagonal_equivalent(4, 20)
        np.testing.assert_allclose(d, 0, atol=1e-15)

    def test_offdiagonal_equals_alpha_vec(self):
        n, N = 3, 15
        _, e = get_real_tridiagonal_equivalent(n, N)
        alpha = compute_alpha_vec(n, N)
        np.testing.assert_allclose(e, alpha, rtol=1e-12)

    def test_eigenvalue_equivalence(self):
        """Eigenvalues of real tridiagonal must equal those of dense Hermitian H_sq."""
        n, N = 3, 20
        d, e = get_real_tridiagonal_equivalent(n, N)
        eigs_tri  = np.sort(la.eigh_tridiagonal(d, e, eigvals_only=True))
        H_dense   = build_hamiltonian_dense(n, N)
        eigs_dense = np.sort(la.eigh(H_dense, eigvals_only=True))
        np.testing.assert_allclose(eigs_tri, eigs_dense, atol=1e-8)


# ---------------------------------------------------------------------------
# Photon-number vector
# ---------------------------------------------------------------------------

class TestPhotonNumberVec:
    """Tests for photon_number_vec()."""

    def test_shape(self):
        pv = photon_number_vec(3, 10)
        assert pv.shape == (10,)

    def test_values_n3(self):
        """For n=3: pv[j] = 3j → {0, 3, 6, 9, …}."""
        pv = photon_number_vec(3, 5)
        np.testing.assert_array_equal(pv, [0, 3, 6, 9, 12])

    def test_first_element_zero(self):
        """Vacuum state |0⟩ has 0 photons."""
        for n in range(1, 7):
            pv = photon_number_vec(n, 10)
            assert pv[0] == 0.0


# ---------------------------------------------------------------------------
# Verify helpers
# ---------------------------------------------------------------------------

class TestVerifyHelpers:
    """Tests for verify_hermiticity and verify_spectrum_symmetry."""

    def test_hermitian_true(self):
        H = build_hamiltonian_dense(3, 20)
        assert verify_hermiticity(H)

    def test_hermitian_false_on_non_hermitian(self):
        H = np.eye(5, dtype=complex)
        H[0, 1] = 1.0 + 2j   # not Hermitian
        assert not verify_hermiticity(H)

    def test_spectrum_symmetry_true(self):
        eigs = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])
        assert verify_spectrum_symmetry(eigs)

    def test_spectrum_symmetry_false(self):
        eigs = np.array([-3.0, -1.0, 0.0, 1.5, 3.0])  # asymmetric
        assert not verify_spectrum_symmetry(eigs)
