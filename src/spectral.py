"""
Spectral analysis of the truncated squeezing Hamiltonian.

Provides:
  - Efficient eigenvalue computation via the real-symmetric-tridiagonal equivalence
    (scipy.linalg.eigh_tridiagonal — Context7 confirmed)
  - Extraction of the k smallest positive eigenvalues
  - Power-law fitting E_j = α · j^γ  (exp_2: near-zero spectral scaling)
  - Asymptotic convergence fitting E_min(N) = E₀ + C · N^{-β}  (exp_3)
  - Large-eigenvalue power-law scaling E ∝ N^α  (exp_4)
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.stats as stats
import scipy.optimize as opt

from src.hamiltonian import get_real_tridiagonal_equivalent


# ---------------------------------------------------------------------------
# Core eigenvalue computation
# ---------------------------------------------------------------------------

def compute_eigenvalues(n: int, N: int) -> np.ndarray:
    """Compute all N eigenvalues of Ĥ_n^(N) (K=0) in ascending order.

    Exploits the unitary equivalence to a real symmetric tridiagonal matrix,
    enabling use of scipy.linalg.eigh_tridiagonal — Context7 confirmed.

    Parameters
    ----------
    n : int
        Squeezing order.
    N : int
        Truncation dimension.

    Returns
    -------
    eigenvalues : np.ndarray, shape (N,), dtype float64
        Sorted eigenvalues in ascending order.
    """
    d, e = get_real_tridiagonal_equivalent(n, N)
    # Using scipy.linalg.eigh_tridiagonal — Context7 confirmed
    eigenvalues = la.eigh_tridiagonal(d, e, eigvals_only=True)
    return eigenvalues  # already sorted ascending


def compute_eigenvalues_with_vectors(n: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute all eigenvalues and eigenvectors of Ĥ_n^(N) (K=0).

    Returns
    -------
    eigenvalues : np.ndarray, shape (N,)
    V : np.ndarray, shape (N, N)
        Columns are eigenvectors.
    """
    d, e = get_real_tridiagonal_equivalent(n, N)
    eigenvalues, V_real = la.eigh_tridiagonal(d, e, eigvals_only=False)

    # Transform back to the original complex basis via D = diag(i^j)
    # D† V_real gives the eigenvectors of the original complex H_sq
    j_arr = np.arange(N)
    D_conj = (1j ** j_arr).conj()   # D†[j,j] = (-i)^j = (i^j)*
    V = D_conj[:, np.newaxis] * V_real  # row-wise multiply

    return eigenvalues, V


# ---------------------------------------------------------------------------
# Extract positive eigenvalues
# ---------------------------------------------------------------------------

def get_positive_eigenvalues(eigenvalues: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return strictly positive eigenvalues, sorted ascending.

    Uses a scale-relative threshold so that the near-zero eigenvalue present
    for odd N is correctly excluded even when its numerical value exceeds the
    default absolute tolerance (which happens for large N).

    For even N: no zero eigenvalue; returns N/2 positive eigenvalues.
    For odd  N: one eigenvalue numerically near zero is excluded; returns
                (N-1)//2 positive eigenvalues.

    Parameters
    ----------
    eigenvalues : np.ndarray
        Full sorted eigenvalue array from compute_eigenvalues.
    tol : float
        Minimum absolute threshold (default 1e-10).  The actual threshold is
        max(tol, max|λ| × 1e-12) to handle numerical near-zeros for large N.
    """
    scale = float(np.max(np.abs(eigenvalues))) if len(eigenvalues) > 0 else 1.0
    threshold = max(tol, scale * 1e-12)
    return np.sort(eigenvalues[eigenvalues > threshold])


def get_k_smallest_positive(n: int, N: int, k: int = 10) -> np.ndarray:
    """Return the k smallest positive eigenvalues of Ĥ_n^(N).

    Parameters
    ----------
    n : int
    N : int
    k : int
        How many smallest positive eigenvalues to return (default 10).

    Returns
    -------
    np.ndarray, shape (min(k, N//2),)
    """
    eigs = compute_eigenvalues(n, N)
    pos  = get_positive_eigenvalues(eigs)
    return pos[:k]


# ---------------------------------------------------------------------------
# Power-law fitting: E_j = α · j^γ   (near-zero spectral density, exp_2)
# ---------------------------------------------------------------------------

def fit_power_law_vs_index(
    eigenvalues_pos: np.ndarray,
    j_start: int = 1,
    j_end: int = 20,
) -> dict:
    """Fit E_j = α · j^γ for j = j_start … j_end using log-log linear regression.

    Parameters
    ----------
    eigenvalues_pos : np.ndarray
        Sorted non-negative eigenvalues (including zero for odd N at index 0).
    j_start : int
        First index to include in fit (1 to skip zero eigenvalue).
    j_end : int
        Last index (inclusive).

    Returns
    -------
    dict with keys: gamma, alpha, r_squared, j_vals, E_vals
    """
    # j_start is the first *label* index (1-based when zero eigenvalue is absent).
    # get_positive_eigenvalues already strips the zero eigenvalue, so the first
    # element of eigenvalues_pos corresponds to label j=1.  Map label j → pos[j-1].
    j_vals = np.arange(j_start, j_end + 1)
    E_vals = eigenvalues_pos[j_start - 1 : j_end]

    # Only fit non-zero, positive values
    mask   = E_vals > 0
    j_fit  = j_vals[mask]
    E_fit  = E_vals[mask]

    if len(j_fit) < 2:
        return {"gamma": np.nan, "alpha": np.nan, "r_squared": np.nan,
                "j_vals": j_vals, "E_vals": E_vals}

    slope, intercept, r_value, _, _ = stats.linregress(np.log(j_fit), np.log(E_fit))
    gamma   = slope
    alpha_c = np.exp(intercept)
    r2      = r_value ** 2
    return {
        "gamma":     gamma,
        "alpha":     alpha_c,
        "r_squared": r2,
        "j_vals":    j_vals,
        "E_vals":    E_vals,
    }


# ---------------------------------------------------------------------------
# Asymptotic value extraction: E_min(N) = E₀ + C · N^{-β}   (exp_3)
# ---------------------------------------------------------------------------

def fit_asymptotic_value(
    N_array: np.ndarray,
    E_min_array: np.ndarray,
) -> dict:
    """Find the asymptotic value E₀ that best linearises log(E_min - E₀) vs log(N).

    For n = 3, 4 the smallest positive eigenvalue converges to a positive E₀.
    We optimise E₀ ∈ [0, min(E_min) * 0.9999] to maximise R² of the log-log fit.

    For n = 1, 2 (E₀ = 0) a direct log-log fit of E_min vs N is performed.

    Parameters
    ----------
    N_array  : np.ndarray
    E_min_array : np.ndarray

    Returns
    -------
    dict with: E0, beta, C, r_squared, log_r_squared, method
    """

    def _fit_quality(E0: float) -> float:
        resid = E_min_array - E0
        if np.any(resid <= 0):
            return 0.0
        slope, intercept, r_val, _, _ = stats.linregress(
            np.log(N_array), np.log(resid)
        )
        return r_val ** 2

    # Direct fit (assume E₀ = 0) — good for n = 1, 2
    slope0, inter0, r0, _, _ = stats.linregress(
        np.log(N_array), np.log(E_min_array)
    )
    beta0  = -slope0
    C0     = np.exp(inter0)
    r2_e0  = r0 ** 2

    # Optimised E₀ fit — good for n = 3, 4
    upper  = E_min_array.min() * 0.9999
    result = opt.minimize_scalar(
        lambda e0: -_fit_quality(e0),
        bounds=(0.0, upper),
        method="bounded",
    )
    E0_opt  = float(result.x)
    resid   = E_min_array - E0_opt
    slope_r, inter_r, r_val_r, _, _ = stats.linregress(
        np.log(N_array), np.log(resid)
    )
    beta_opt = -slope_r
    C_opt    = np.exp(inter_r)
    r2_opt   = r_val_r ** 2

    # Return the better fit
    if r2_opt > r2_e0 and E0_opt > 1e-6:
        return {
            "E0":           E0_opt,
            "beta":         beta_opt,
            "C":            C_opt,
            "r_squared":    r2_opt,
            "log_r_squared": r2_opt,
            "method":       "optimised_E0",
        }
    else:
        return {
            "E0":           0.0,
            "beta":         beta0,
            "C":            C0,
            "r_squared":    r2_e0,
            "log_r_squared": r2_e0,
            "method":       "direct_loglog",
        }


# ---------------------------------------------------------------------------
# Large-eigenvalue power-law: E_max ∝ N^α   (exp_4)
# ---------------------------------------------------------------------------

def fit_large_eigenvalue_scaling(
    N_array: np.ndarray,
    E_array: np.ndarray,
) -> dict:
    """Fit E ∝ N^α via log-log linear regression.

    Parameters
    ----------
    N_array : np.ndarray
        Array of truncation sizes.
    E_array : np.ndarray
        Eigenvalue at a fixed spectral position for each N.

    Returns
    -------
    dict with: alpha, C, r_squared
    """
    slope, intercept, r_val, _, _ = stats.linregress(
        np.log(N_array), np.log(E_array)
    )
    return {
        "alpha":      slope,
        "C":          np.exp(intercept),
        "r_squared":  r_val ** 2,
    }


def extract_spectral_positions(
    eigenvalues: np.ndarray,
    N: int,
) -> dict[str, float]:
    """Extract eigenvalues at three canonical spectral positions.

    Positions (0-indexed from sorted ascending array):
      - 'max'    : N-1  (most positive eigenvalue)
      - 'upper_q': floor(3N/4)  (upper quartile)
      - 'mid_plus': floor(11N/20)  (just above centre)

    Parameters
    ----------
    eigenvalues : np.ndarray, shape (N,), sorted ascending
    N : int

    Returns
    -------
    dict mapping position name → eigenvalue
    """
    idx_max     = N - 1
    idx_uq      = int(3 * N / 4)
    idx_mp      = int(11 * N / 20)
    return {
        "max":      float(eigenvalues[idx_max]),
        "upper_q":  float(eigenvalues[idx_uq]),
        "mid_plus": float(eigenvalues[idx_mp]),
    }
