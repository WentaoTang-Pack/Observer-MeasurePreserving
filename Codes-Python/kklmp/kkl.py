"""Deep KKL observer (Definition 3 of the manuscript).

The observer is the cascade of m first-order filters

    z_{t+1} = A z_t + b y_t,   A = [[beta, 0, ...], [1-beta, beta, ...], ...],
                               b = (1-beta, 0, ..., 0),

and its injection is zeta(x) = (zeta_0(x), ..., zeta_{m-1}(x)) with

    zeta_k(x) = sum_{t>=0} C(k+t, k) beta^t (1-beta)^{k+1} h(f^{-(k+t+1)}(x)).

The data-driven algorithms truncate the series at t = ell - m (ell >= m).

Efficiency note: in the Matlab code the truncated series is evaluated with
nested loops over samples, k and t (and, in test2.m, an inner loop over the
kernel expansion of h_hat).  Here it is a single matrix product
``z = H @ W.T`` where ``H[:, s-1] = h(f^{-s}(x))`` is the output history and
``W[k, k+t] = C(k+t, k) beta^t (1-beta)^{k+1}``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import comb


def observer_matrices(beta: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Filter matrices (A, b) of the order-m deep KKL observer."""
    A = beta * np.eye(m) + (1.0 - beta) * np.eye(m, k=-1)
    b = np.zeros(m)
    b[0] = 1.0 - beta
    return A, b


def coefficient_table(m: int, beta: float, ell: int) -> np.ndarray:
    """coef[k, t] = C(k+t, k) beta^t (1-beta)^(k+1),  k = 0..m-1,  t = 0..ell-m."""
    k = np.arange(m)[:, None]
    t = np.arange(ell - m + 1)[None, :]
    return comb(k + t, k) * beta**t * (1.0 - beta) ** (k + 1)


def history_weights(m: int, beta: float, ell: int) -> np.ndarray:
    """Weights W (m x ell) such that zeta_tilde(x) = W @ (h(f^{-1}x), ..., h(f^{-ell}x)).

    The largest delay used is (m-1) + (ell-m) + 1 = ell.
    """
    coef = coefficient_table(m, beta, ell)
    W = np.zeros((m, ell))
    for k in range(m):
        W[k, k: k + ell - m + 1] = coef[k]
    return W


def zeta_from_history(H: np.ndarray, m: int, beta: float, ell: int) -> np.ndarray:
    """Truncated zeta from output histories.

    Parameters
    ----------
    H : array (n, >= ell), ``H[i, s-1] = h(f^{-s}(x^{(i)}))`` for s = 1, 2, ...

    Returns
    -------
    z : array (n, m)
    """
    W = history_weights(m, beta, ell)
    return np.asarray(H)[:, :ell] @ W.T


def zeta_from_eigenvalues(lam: np.ndarray, m: int, beta: float, ell: int) -> np.ndarray:
    """Weights w[k, p] = sum_t coef[k, t] lam_p^(k+t+1) used by Algorithm 3 (test3.m).

    (The closed form of the untruncated series would be
    ((1-beta) lam / (1 - beta lam))^(k+1); the truncated sum is kept here to
    reproduce the Matlab code.)
    """
    coef = coefficient_table(m, beta, ell)
    lam = np.asarray(lam)[None, :]
    w = np.zeros((m, lam.shape[1]), dtype=complex)
    for k in range(m):
        t = np.arange(ell - m + 1)[:, None]
        w[k] = (coef[k][:, None] * lam ** (k + t + 1)).sum(axis=0)
    return w


def run_observer(y: np.ndarray, A: np.ndarray, b: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """Observer states z_0, ..., z_T driven by outputs y_0, ..., y_{T-1}."""
    y = np.asarray(y, float)
    T = len(y)
    z = np.empty((T + 1, A.shape[0]))
    z[0] = z0
    for t in range(T):
        z[t + 1] = A @ z[t] + b * y[t]
    return z
