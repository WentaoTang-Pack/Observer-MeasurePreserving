"""Kernels, kernel ridge regression (KRR) and cross-validation.

Translation of ``wendland.m``, the kernel/KRR parts of ``test1.m``, ``test2.m``,
``test3.m`` and ``test1_cv.m``.

Efficiency notes (relative to the Matlab code)
----------------------------------------------
* Kernel (Gram) matrices are formed in one vectorized call (``cdist``) instead
  of double loops over sample pairs.
* KRR systems ``(G + alpha I) c = x`` are solved by a Cholesky factorization
  (the matrix is symmetric positive definite), exactly the solution computed
  by Matlab's backslash in this case.
* Cross-validation: the pairwise squared distances are computed once and
  reused for every (alpha, sigma) pair and fold; the hyperparameter grid is
  evaluated in parallel threads.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
def wendland(r: np.ndarray, width: float = 1.0) -> np.ndarray:
    """Wendland function phi_{3,1} (d_x = 3, k = 1, H^3-equivalent RKHS).

    ``wendland.m``: rr = max(1 - r/width, 0);  out = 5 rr^4 - 4 rr^5
    (= (1 - r/w)_+^4 (4 r/w + 1)).
    """
    rr = np.maximum(1.0 - np.asarray(r) / width, 0.0)
    rr2 = rr * rr
    return rr2 * rr2 * (5.0 - 4.0 * rr)


def wendland_matrix(X: np.ndarray, Y: np.ndarray, width: float) -> np.ndarray:
    """Matrix [varkappa(x_i, y_j)]_{ij} of the Wendland (x-space) kernel."""
    return wendland(cdist(np.atleast_2d(X), np.atleast_2d(Y)), width)


def gaussian_matrix(Z1: np.ndarray, Z2: np.ndarray, width: float) -> np.ndarray:
    """Matrix [kappa(z_i, z_j)]_{ij} with kappa(z, z') = exp(-|z - z'|^2 / width^2)."""
    D2 = cdist(np.atleast_2d(Z1), np.atleast_2d(Z2), "sqeuclidean")
    return np.exp(-D2 / width**2)


# --------------------------------------------------------------------------
# Kernel ridge regression
# --------------------------------------------------------------------------
def krr_solve(G: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    """Coefficients c = (G + alpha I)^{-1} Y (Eq. (19) of the manuscript, corrected)."""
    n = G.shape[0]
    Greg = G + alpha * np.eye(n)
    try:
        return cho_solve(cho_factor(Greg, lower=True, check_finite=False), Y,
                         check_finite=False)
    except np.linalg.LinAlgError:  # fall back if numerically not SPD
        return np.linalg.solve(Greg, Y)


class KRRPredictor:
    """x_hat = zeta_dagger_hat(z) = sum_i c_i kappa(z_i, z) with a Gaussian kernel.

    Equivalent to ``predictor = @(z) c'*kernel_z(z_KRR, z)`` in comparison.m,
    but evaluates a whole batch of query points at once.
    """

    def __init__(self, z_train: np.ndarray, coef: np.ndarray, width: float):
        self.z_train = np.asarray(z_train, float)
        self.coef = np.asarray(coef, float)
        self.width = float(width)

    @classmethod
    def fit(cls, z_train, x_train, width, alpha):
        G = gaussian_matrix(z_train, z_train, width)
        return cls(z_train, krr_solve(G, x_train, alpha), width)

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, float)
        out = gaussian_matrix(np.atleast_2d(Z), self.z_train, self.width) @ self.coef
        return out[0] if Z.ndim == 1 else out


def cv_error(D2: np.ndarray, X: np.ndarray, alpha: float, width: float,
             n_folds: int = 5) -> float:
    """K-fold cross-validated MSE of Gaussian KRR (``test1_cv.m``).

    Folds are CONTIGUOUS index blocks, exactly as in the Matlab code
    (``floor((cv-1)/K*n)+1 : floor(cv/K*n)``).  The error of a fold is
    ||x_pred - x_val||_F^2 / n_val (summed over the state components), and the
    returned value is the average over folds.

    Parameters
    ----------
    D2 : (n, n) matrix of squared distances between the z-samples.
    X  : (n, d) targets.
    """
    n = D2.shape[0]
    err = 0.0
    for cv in range(1, n_folds + 1):
        lo, hi = int(np.floor((cv - 1) / n_folds * n)), int(np.floor(cv / n_folds * n))
        val = np.arange(lo, hi)
        tr = np.setdiff1d(np.arange(n), val)
        G_tr = np.exp(-D2[np.ix_(tr, tr)] / width**2)
        c = krr_solve(G_tr, X[tr], alpha)
        x_pred = np.exp(-D2[np.ix_(val, tr)] / width**2) @ c
        err += np.sum((x_pred - X[val]) ** 2) / len(val)
    return err / n_folds


def cv_grid(Z: np.ndarray, X: np.ndarray, alphas, widths, n_folds: int = 5,
            n_jobs: int = -1) -> np.ndarray:
    """Cross-validation errors on the grid alphas x widths (parallel over the grid).

    Returns an array ``errors[i, j]`` for ``alphas[i]`` and ``widths[j]``, as the
    ``errors`` matrix in test1.m.
    """
    D2 = cdist(Z, Z, "sqeuclidean")
    pairs = [(a, w) for a in alphas for w in widths]
    vals = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(cv_error)(D2, X, a, w, n_folds) for a, w in pairs
    )
    return np.asarray(vals).reshape(len(alphas), len(widths))
