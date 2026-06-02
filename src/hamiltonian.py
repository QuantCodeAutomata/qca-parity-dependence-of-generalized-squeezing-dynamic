"""
Hamiltonian construction for generalized squeezing dynamics.

The truncated squeezing Hamiltonian Ĥ_n^(N) operates in the restricted invariant
subspace H_n = span{|jn⟩ : j = 0, 1, …, N-1}.  In that basis the matrix is a
complex Hermitian tridiagonal:

    H_sq[j+1, j] = +i · α_j
    H_sq[j, j+1] = -i · α_j          (off-diagonal elements)
    H_sq[j, j]   = 0                  (all diagonals vanish)

where  α_j = sqrt( ∏_{k=1}^{n} (j·n + k) ).

An optional Kerr regularisation of order h adds a diagonal contribution:

    H_kerr[j, j] = (K / h!) · ∏_{m=0}^{h-1} (n·j - m)

which for h=2  gives  K · (n·j)(n·j - 1)
and   for h=4  gives  (K/24) · (n·j)(n·j-1)(n·j-2)(n·j-3).

Key trick (Unitary equivalence):
    H_sq with purely-imaginary off-diagonal is unitarily equivalent to a *real*
    symmetric tridiagonal via D = diag(i^j, j = 0 … N-1):

        D† · H_sq · D  has diagonal zero and off-diagonal ±α_j (alternating).

    When we need only eigenvalues (no dynamics), we call
    scipy.linalg.eigh_tridiagonal(zeros(N), alpha_vec, eigvals_only=True).
    The eigenvalue set is the same (modulo sign changes absorbed by the
    unitary transformation being equivalent).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from typing import Optional


# ---------------------------------------------------------------------------
# Alpha-vector helpers
# ---------------------------------------------------------------------------

def compute_alpha_vec(n: int, N: int) -> np.ndarray:
    """Compute the off-diagonal squeezing coupling vector α_j, j = 0 … N-2.

    Parameters
    ----------
    n : int
        Squeezing order (n ≥ 1).
    N : int
        Truncation dimension (number of basis states).

    Returns
    -------
    alpha_vec : np.ndarray, shape (N-1,)
        α_j = sqrt( ∏_{k=1}^{n} (j·n + k) )  for j = 0 … N-2.
    """
    if N <= 1:
        return np.array([], dtype=np.float64)

    j_arr = np.arange(N - 1, dtype=np.float64)  # j = 0 … N-2

    # Logarithmic computation to avoid overflow for large n, N
    log_alpha = np.zeros(N - 1, dtype=np.float64)
    for k in range(1, n + 1):
        log_alpha += np.log(j_arr * n + k)
    log_alpha *= 0.5
    return np.exp(log_alpha)


# ---------------------------------------------------------------------------
# Kerr diagonal helpers
# ---------------------------------------------------------------------------

def compute_kerr_diagonal(n: int, h: int, K: float, N: int) -> np.ndarray:
    """Compute the Kerr interaction diagonal elements.

    Convention (matching paper):
    - h = 2 (quadratic Kerr): D[j] = K · (n·j)(n·j - 1)
      The coefficient K is the bare coupling — no factorial normalisation.
    - h = 4 (quartic Kerr):   D[j] = (K / 4!) · (n·j)(n·j-1)(n·j-2)(n·j-3)
      The coefficient K is divided by h! = 24.

    Parameters
    ----------
    n : int
        Squeezing order.
    h : int
        Kerr interaction order (2 = quadratic, 4 = quartic).
    K : float
        Kerr coefficient.
    N : int
        Truncation dimension.

    Returns
    -------
    kerr_diag : np.ndarray, shape (N,)
        Diagonal elements of the Kerr term.
    """
    import math
    j_arr = np.arange(N, dtype=np.float64)
    kerr_diag = np.ones(N, dtype=np.float64)
    for m in range(h):
        kerr_diag *= (n * j_arr - m)
    # h=2: bare coefficient K (no factorial); h>=4: divide by h!
    if h >= 4:
        kerr_diag *= K / math.factorial(h)
    else:
        kerr_diag *= K
    return kerr_diag


# ---------------------------------------------------------------------------
# Dense Hamiltonian (for N ≤ ~2000)
# ---------------------------------------------------------------------------

def build_hamiltonian_dense(
    n: int,
    N: int,
    K: float = 0.0,
    h: int = 2,
) -> np.ndarray:
    """Build the full N×N complex Hermitian Hamiltonian as a dense array.

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.
    K : float
        Kerr coefficient (default 0 → no Kerr term).
    h : int
        Kerr interaction order (2 = quadratic, 4 = quartic).

    Returns
    -------
    H : np.ndarray, shape (N, N), dtype=complex128
        Complex Hermitian Hamiltonian matrix.
    """
    alpha_vec = compute_alpha_vec(n, N)
    H = np.zeros((N, N), dtype=np.complex128)

    # Squeezing off-diagonal elements
    # H[j+1, j] = +i α_j   (sub-diagonal, offset -1)
    # H[j, j+1] = -i α_j   (super-diagonal, offset +1)
    idx = np.arange(N - 1)
    H[idx + 1, idx] = 1j * alpha_vec
    H[idx, idx + 1] = -1j * alpha_vec

    # Optional Kerr diagonal
    if K != 0.0:
        kerr_diag = compute_kerr_diagonal(n, h, K, N)
        H[np.arange(N), np.arange(N)] = kerr_diag

    return H


# ---------------------------------------------------------------------------
# Sparse Hamiltonian (for N > 2000)
# ---------------------------------------------------------------------------

def build_hamiltonian_sparse(
    n: int,
    N: int,
    K: float = 0.0,
    h: int = 2,
) -> sp.csc_matrix:
    """Build the N×N complex Hermitian Hamiltonian as a CSC sparse matrix.

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.
    K : float
        Kerr coefficient (default 0 → no Kerr term).
    h : int
        Kerr interaction order (2 = quadratic, 4 = quartic).

    Returns
    -------
    H_sparse : scipy.sparse.csc_matrix, shape (N, N)
        Sparse complex Hermitian Hamiltonian.
    """
    alpha_vec = compute_alpha_vec(n, N)

    # sub-diagonal (offset -1): H[j+1, j] = +i α_j
    # super-diagonal (offset +1): H[j, j+1] = -i α_j
    diagonals = [1j * alpha_vec, -1j * alpha_vec]
    offsets   = [-1, 1]

    if K != 0.0:
        kerr_diag = compute_kerr_diagonal(n, h, K, N).astype(np.complex128)
        diagonals = [kerr_diag] + diagonals
        offsets   = [0] + offsets

    H_sparse = sp.diags(
        diagonals,
        offsets,
        shape=(N, N),
        dtype=np.complex128,
        format="csc",
    )
    return H_sparse


# ---------------------------------------------------------------------------
# Unitary equivalence: real symmetric tridiagonal for eigenvalue-only problems
# ---------------------------------------------------------------------------

def get_real_tridiagonal_equivalent(n: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the real symmetric tridiagonal equivalent of H_sq (K=0 only).

    The complex Hermitian H_sq is unitarily equivalent via D = diag(i^j) to a
    real symmetric tridiagonal with:
      d = zeros(N)
      e = alpha_vec  (all-positive off-diagonal)

    scipy.linalg.eigh_tridiagonal(d, e, eigvals_only=True) yields the same
    eigenvalue set as scipy.linalg.eigh(H_sq.toarray(), eigvals_only=True).

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.

    Returns
    -------
    d : np.ndarray, shape (N,)
        Diagonal (all zeros).
    e : np.ndarray, shape (N-1,)
        Off-diagonal (= alpha_vec).
    """
    d = np.zeros(N, dtype=np.float64)
    e = compute_alpha_vec(n, N)
    return d, e


# ---------------------------------------------------------------------------
# Photon-number operator in restricted basis
# ---------------------------------------------------------------------------

def photon_number_vec(n: int, N: int) -> np.ndarray:
    """Return the photon-number eigenvalues in the restricted basis.

    In the restricted invariant subspace H_n, basis state j corresponds to
    the Fock state |j·n⟩, which has j·n photons.

    Parameters
    ----------
    n : int
        Squeezing order (Fock spacing).
    N : int
        Number of basis states.

    Returns
    -------
    photon_vec : np.ndarray, shape (N,)
        photon_vec[j] = j * n.
    """
    return n * np.arange(N, dtype=np.float64)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def verify_hermiticity(H: np.ndarray, tol: float = 1e-12) -> bool:
    """Check that a dense matrix H is Hermitian within tolerance."""
    return bool(np.max(np.abs(H - H.conj().T)) < tol)


def verify_spectrum_symmetry(eigenvalues: np.ndarray, tol: float = 1e-8) -> bool:
    """Check that the eigenvalue array is symmetric about zero (±λ pairs)."""
    eigs_sorted = np.sort(eigenvalues)
    return bool(np.allclose(eigs_sorted, -eigs_sorted[::-1], atol=tol))
