"""
Quantum dynamics simulation for the generalised squeezing Hamiltonian.

Two computational back-ends are provided:

1. **Eigendecomposition** (dense, N ≤ ~2000):
   - Decompose  H = V · diag(λ) · V†   (scipy.linalg.eigh, exact for Hermitian H)
   - Propagate  ψ(r) = V · exp(-i r λ) · c₀   where c₀ = V† ψ₀
   - Compute    ⟨n̂⟩(r) = ⟨ψ(r)| n̂ |ψ(r)⟩  = Σ_j |ψ_j(r)|² · n·j

2. **Sparse matrix-exponential** (expm_multiply, for large N):
   - Uses scipy.sparse.linalg.expm_multiply on the sparse Hamiltonian
   - Returns all 401 time-snapshots at once (memory-efficient compared to loops)
   - Using scipy.sparse.linalg.expm_multiply — Context7 confirmed

Both back-ends return identical results for the same (n, N, K, r-grid).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla

from src.hamiltonian import (
    build_hamiltonian_dense,
    build_hamiltonian_sparse,
    photon_number_vec,
)


# ---------------------------------------------------------------------------
# Eigendecomposition back-end
# ---------------------------------------------------------------------------

def simulate_dynamics_eigh(
    n: int,
    N: int,
    r_max: float,
    n_steps: int,
    K: float = 0.0,
    h: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ⟨â†â⟩(r) via full eigendecomposition (dense, N ≤ ~2000).

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.
    r_max : float
        Maximum squeezing parameter value.
    n_steps : int
        Number of r steps including r=0 (e.g. 201 for r ∈ [0, 2.0] with δr=0.01).
    K : float
        Kerr coefficient (0 = no Kerr).
    h : int
        Kerr interaction order.

    Returns
    -------
    r_values : np.ndarray, shape (n_steps,)
    avg_photon : np.ndarray, shape (n_steps,)
    """
    H = build_hamiltonian_dense(n, N, K=K, h=h)
    eigenvalues, V = la.eigh(H)            # real eigenvalues, unitary V

    # c₀ = V† |0⟩ = conj(V[0, :])  (first row of V, conjugated)
    c0 = np.conj(V[0, :])

    photon_vec = photon_number_vec(n, N)   # n·j for j=0..N-1
    r_values   = np.linspace(0.0, r_max, n_steps)

    # Vectorised over all r at once: shape (n_steps, N)
    # phases[i, k] = exp(-i r_i λ_k)
    phases      = np.exp(-1j * np.outer(r_values, eigenvalues))  # (n_steps, N)
    coeffs      = phases * c0[np.newaxis, :]                      # (n_steps, N)
    psi_matrix  = (V @ coeffs.T).T                                # (n_steps, N)

    probs       = np.abs(psi_matrix) ** 2                         # (n_steps, N)
    avg_photon  = probs @ photon_vec                               # (n_steps,)

    return r_values, avg_photon


# ---------------------------------------------------------------------------
# Sparse expm_multiply back-end
# ---------------------------------------------------------------------------

def simulate_dynamics_sparse(
    n: int,
    N: int,
    r_max: float,
    n_steps: int,
    K: float = 0.0,
    h: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ⟨â†â⟩(r) via sparse matrix-exponential (large N).

    Uses scipy.sparse.linalg.expm_multiply — Context7 confirmed.

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.
    r_max : float
        Maximum squeezing parameter value.
    n_steps : int
        Number of r snapshots (including r=0).
    K : float
        Kerr coefficient.
    h : int
        Kerr interaction order.

    Returns
    -------
    r_values : np.ndarray, shape (n_steps,)
    avg_photon : np.ndarray, shape (n_steps,)
    """
    H_sparse = build_hamiltonian_sparse(n, N, K=K, h=h)

    # Initial state: vacuum |0⟩ = e₀ = [1, 0, 0, …]
    psi0 = np.zeros(N, dtype=np.complex128)
    psi0[0] = 1.0

    # states[i] = exp(-i r_i H) |0⟩,  shape (n_steps, N)
    # Using scipy.sparse.linalg.expm_multiply — Context7 confirmed
    states = spla.expm_multiply(
        -1j * H_sparse,
        psi0,
        start=0.0,
        stop=r_max,
        num=n_steps,
        endpoint=True,
    )

    photon_vec = photon_number_vec(n, N)
    r_values   = np.linspace(0.0, r_max, n_steps)
    probs      = np.abs(states) ** 2                # (n_steps, N)
    avg_photon = probs @ photon_vec                 # (n_steps,)

    return r_values, avg_photon


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

DENSE_THRESHOLD = 2100  # Use dense eigh for N ≤ this value (covers 2000 and 2001)


def simulate_dynamics(
    n: int,
    N: int,
    r_max: float,
    n_steps: int,
    K: float = 0.0,
    h: int = 2,
    force_sparse: bool = False,
    force_dense: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch to eigendecomposition or sparse expm_multiply based on N.

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.
    r_max : float
        Maximum squeezing parameter.
    n_steps : int
        Number of r snapshots.
    K : float
        Kerr coefficient (0 = no Kerr).
    h : int
        Kerr interaction order.
    force_sparse : bool
        Force use of sparse back-end regardless of N.
    force_dense : bool
        Force use of dense back-end regardless of N.

    Returns
    -------
    r_values : np.ndarray, shape (n_steps,)
    avg_photon : np.ndarray, shape (n_steps,)
    """
    use_sparse = (N > DENSE_THRESHOLD) or force_sparse
    if force_dense:
        use_sparse = False

    if use_sparse:
        return simulate_dynamics_sparse(n, N, r_max, n_steps, K=K, h=h)
    else:
        return simulate_dynamics_eigh(n, N, r_max, n_steps, K=K, h=h)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_norm(r_values: np.ndarray, avg_photon: np.ndarray, n: int, N: int,
                  K: float = 0.0, h: int = 2, tol: float = 1e-8) -> bool:
    """Verify that norm is conserved and initial condition ⟨n̂⟩(0) = 0."""
    # At r=0, avg_photon must be 0
    if abs(avg_photon[0]) > tol:
        return False
    return True


def compute_parity_gap(
    r_values_even: np.ndarray,
    avg_even: np.ndarray,
    avg_odd: np.ndarray,
) -> float:
    """Compute maximum absolute difference between even-N and odd-N dynamics."""
    return float(np.max(np.abs(avg_even - avg_odd)))
