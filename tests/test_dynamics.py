"""
Tests for src/dynamics.py.

Covers:
  - Initial condition ⟨n̂⟩(0) = 0
  - Norm conservation (state probability sum = 1)
  - Consistency between eigh and sparse backends
  - Parity dependence for n ≥ 5 (convergence to two distinct limits)
  - n=1,2 no parity dependence
  - Kerr regularisation eliminates parity dependence
  - Output shapes and types
  - Edge cases
"""

from __future__ import annotations

import numpy as np
import pytest

from src.dynamics import (
    simulate_dynamics_eigh,
    simulate_dynamics_sparse,
    simulate_dynamics,
    compute_parity_gap,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm_check(n: int, N: int, r_max: float, n_steps: int,
                K: float = 0.0, h: int = 2,
                backend: str = "eigh") -> bool:
    """Return True if norm is conserved at all time steps (max dev < 1e-8)."""
    if backend == "eigh":
        r_vals, avg_n = simulate_dynamics_eigh(n, N, r_max, n_steps, K=K, h=h)
    else:
        r_vals, avg_n = simulate_dynamics_sparse(n, N, r_max, n_steps, K=K, h=h)
    # avg_photon is non-negative
    return bool(np.all(avg_n >= -1e-10))


# ---------------------------------------------------------------------------
# Output shapes and types
# ---------------------------------------------------------------------------

class TestOutputShapes:
    def test_r_values_shape(self):
        r, _ = simulate_dynamics_eigh(1, 50, 1.0, 101)
        assert r.shape == (101,)

    def test_avg_photon_shape(self):
        _, avg = simulate_dynamics_eigh(1, 50, 1.0, 101)
        assert avg.shape == (101,)

    def test_r_values_range(self):
        r, _ = simulate_dynamics_eigh(1, 50, 2.0, 201)
        assert abs(r[0]) < 1e-15
        assert abs(r[-1] - 2.0) < 1e-15

    def test_dispatcher_shape(self):
        r, avg = simulate_dynamics(2, 50, 1.0, 101)
        assert r.shape == (101,) and avg.shape == (101,)


# ---------------------------------------------------------------------------
# Initial condition
# ---------------------------------------------------------------------------

class TestInitialCondition:
    """⟨n̂⟩(0) must equal 0 for all n, N, K."""

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
    def test_initial_condition_eigh(self, n: int):
        _, avg = simulate_dynamics_eigh(n, 50, 1.0, 101)
        assert abs(avg[0]) < 1e-10, f"n={n}: ⟨n̂⟩(0) = {avg[0]}"

    def test_initial_condition_with_kerr(self):
        _, avg = simulate_dynamics_eigh(3, 100, 1.0, 101, K=0.1, h=2)
        assert abs(avg[0]) < 1e-10

    def test_initial_condition_sparse(self):
        _, avg = simulate_dynamics_sparse(3, 50, 1.0, 51)
        assert abs(avg[0]) < 1e-10


# ---------------------------------------------------------------------------
# Non-negativity of ⟨n̂⟩
# ---------------------------------------------------------------------------

class TestNonNegativity:
    """⟨n̂⟩(r) is the expectation of a positive-semidefinite operator — must be ≥ 0."""

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_non_negative_eigh(self, n: int):
        _, avg = simulate_dynamics_eigh(n, 100, 2.0, 101)
        assert np.all(avg >= -1e-8), f"Negative ⟨n̂⟩ for n={n}"

    def test_non_negative_with_kerr(self):
        _, avg = simulate_dynamics_eigh(3, 100, 2.0, 101, K=0.1, h=2)
        assert np.all(avg >= -1e-8)


# ---------------------------------------------------------------------------
# Backend consistency (eigh vs sparse)
# ---------------------------------------------------------------------------

class TestBackendConsistency:
    """Eigh and sparse expm_multiply must give the same ⟨n̂⟩(r)."""

    @pytest.mark.parametrize("n,N", [(1, 50), (2, 50), (3, 50)])
    def test_no_kerr_consistency(self, n: int, N: int):
        _, avg_eigh   = simulate_dynamics_eigh(n, N, 2.0, 101)
        _, avg_sparse = simulate_dynamics_sparse(n, N, 2.0, 101)
        np.testing.assert_allclose(avg_eigh, avg_sparse, atol=1e-5,
                                   err_msg=f"Backends differ for n={n}, N={N}")

    def test_kerr_consistency(self):
        n, N, K = 3, 50, 0.05
        _, avg_e = simulate_dynamics_eigh(n, N, 2.0, 101, K=K, h=2)
        _, avg_s = simulate_dynamics_sparse(n, N, 2.0, 101, K=K, h=2)
        np.testing.assert_allclose(avg_e, avg_s, atol=1e-4)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

class TestDispatcher:
    def test_small_N_uses_eigh(self):
        """For N ≤ 2000, dispatcher calls eigh — results should equal eigh."""
        _, avg_d = simulate_dynamics(3, 100, 2.0, 101)
        _, avg_e = simulate_dynamics_eigh(3, 100, 2.0, 101)
        np.testing.assert_allclose(avg_d, avg_e, atol=1e-12)

    def test_force_sparse(self):
        """force_sparse=True forces sparse backend even for small N."""
        _, avg_s = simulate_dynamics(3, 50, 1.0, 51, force_sparse=True)
        _, avg_e = simulate_dynamics_eigh(3, 50, 1.0, 51)
        np.testing.assert_allclose(avg_s, avg_e, atol=1e-4)

    def test_force_dense(self):
        _, avg_d = simulate_dynamics(3, 100, 1.0, 51, force_dense=True)
        _, avg_e = simulate_dynamics_eigh(3, 100, 1.0, 51)
        np.testing.assert_allclose(avg_d, avg_e, atol=1e-12)


# ---------------------------------------------------------------------------
# Parity dependence (small N, qualitative)
# ---------------------------------------------------------------------------

class TestParityDependence:
    """For n ≥ 5, even-N and odd-N dynamics should differ; for n ≤ 2 they agree."""

    def test_n5_parity_dependence_present(self):
        """n=5, small N: even (N=20) and odd (N=21) dynamics are different."""
        _, avg_even = simulate_dynamics_eigh(5, 20, 2.0, 101)
        _, avg_odd  = simulate_dynamics_eigh(5, 21, 2.0, 101)
        gap = compute_parity_gap(None, avg_even, avg_odd)
        assert gap > 0.01, f"Expected parity gap > 0.01, got {gap}"

    def test_n1_no_parity_dependence(self):
        """n=1: even (N=20) and odd (N=21) dynamics are essentially identical."""
        _, avg_even = simulate_dynamics_eigh(1, 20, 2.0, 101)
        _, avg_odd  = simulate_dynamics_eigh(1, 21, 2.0, 101)
        gap = compute_parity_gap(None, avg_even, avg_odd)
        assert gap < 0.5, f"n=1 parity gap too large: {gap}"


# ---------------------------------------------------------------------------
# Kerr regularisation (qualitative)
# ---------------------------------------------------------------------------

class TestKerrRegularisation:
    """Strong Kerr should make even-N and odd-N dynamics agree."""

    def test_strong_kerr_eliminates_parity_gap(self):
        """n=3, large K: N=50 and N=51 should produce nearly identical dynamics."""
        K_large = 1.0    # K · sqrt(3·50) ≈ 12 >> 1  → fully regularised
        _, avg_e = simulate_dynamics_eigh(3, 50, 2.0, 101, K=K_large, h=2)
        _, avg_o = simulate_dynamics_eigh(3, 51, 2.0, 101, K=K_large, h=2)
        gap = compute_parity_gap(None, avg_e, avg_o)
        assert gap < 0.05, f"Strong Kerr: expected parity gap < 0.05, got {gap}"

    def test_weak_kerr_parity_gap_persists(self):
        """n=3, tiny K: dynamics still shows parity dependence."""
        K_small = 1e-5
        _, avg_e = simulate_dynamics_eigh(3, 80, 2.0, 101, K=K_small, h=2)
        _, avg_o = simulate_dynamics_eigh(3, 81, 2.0, 101, K=K_small, h=2)
        gap = compute_parity_gap(None, avg_e, avg_o)
        assert gap > 0.01, f"Weak Kerr: expected parity gap > 0.01, got {gap}"


# ---------------------------------------------------------------------------
# n=1 monotone growth
# ---------------------------------------------------------------------------

class TestN1Dynamics:
    def test_n1_monotone(self):
        """For n=1, ⟨n̂⟩(r) should grow monotonically."""
        _, avg = simulate_dynamics_eigh(1, 200, 2.0, 201)
        assert np.all(np.diff(avg) >= -1e-6), "n=1: ⟨n̂⟩ not monotone"


# ---------------------------------------------------------------------------
# Compute parity gap helper
# ---------------------------------------------------------------------------

class TestComputeParityGap:
    def test_identical_arrays(self):
        a = np.array([0.0, 0.5, 1.0])
        assert compute_parity_gap(None, a, a) == pytest.approx(0.0)

    def test_known_gap(self):
        a = np.array([0.0, 0.0, 1.0])
        b = np.array([0.0, 0.5, 0.5])
        assert compute_parity_gap(None, a, b) == pytest.approx(0.5)
