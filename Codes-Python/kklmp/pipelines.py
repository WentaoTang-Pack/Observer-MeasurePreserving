"""Algorithms 1 and 2 as functions of their hyperparameters (used by nb5 and nb6).

They reproduce the steps of nb1 and nb2 (and of test1.m / test2.m) with every
hyperparameter exposed, and optionally with measurement noise in the training
outputs.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import nbinom

from .kernels import KRRPredictor, krr_solve, wendland_matrix
from .kkl import history_weights, zeta_from_history
from .systems import simulate_lorenz


def truncation_tail(m: int, beta: float, ell: int) -> float:
    """Largest (over k) total weight of the truncated terms t > ell - m of zeta_k (sum_t a_kt = 1)."""
    # a_kt = NegBin(t; k+1, 1-beta) pmf; tail = P(T > ell - m)
    return max(nbinom.sf(ell - m, k + 1, 1 - beta) for k in range(m))


def ell_for_tail(m: int, beta: float, tol: float = 1e-3) -> int:
    """Smallest truncation length ell with truncation_tail(m, beta, ell) <= tol."""
    ell = m
    while truncation_tail(m, beta, ell) > tol:
        ell += 1
    return ell


def alg1_data(n: int = 1000, seed: int = 0, box: float = 15.0, dt: float = 0.01,
              n_hist: int = 150, burn: float = 3.0):
    """Samples on the attractor and their output histories, as in nb1.

    Returns x (n, 3) and H (n, n_hist) with H[i, s-1] = h(f^{-s}(x_i)), h(x) = x_2.
    """
    rng = np.random.default_rng(seed)
    X0 = (2 * rng.random((n, 3)) - 1) * box
    orbits = simulate_lorenz(X0, dt, burn)[:, -(n_hist + 1):, :]
    return orbits[:, -1, :], orbits[:, -2::-1, 1]


def alg1_fit(x, H, m=3, beta=0.9, ell=100, sigma_z=10.0, alpha=1e-4, noise_sigma=0.0, rng=None):
    """Algorithm 1: truncated zeta from (possibly noisy) output histories, then KRR."""
    if noise_sigma > 0:
        H = H + noise_sigma * rng.standard_normal(H.shape)
    z = zeta_from_history(H, m, beta, ell)
    return KRRPredictor.fit(z, x, sigma_z, alpha), z


def alg2_data(n: int = 1000, ell_max: int = 200, x0=(5.0, 5.0, 5.0), burn_in: int = 300, dt: float = 0.01):
    """One orbit from x0: burn_in steps, then n + ell_max points (enough data for any ell <= ell_max)."""
    return simulate_lorenz(np.asarray(x0, float), dt, (burn_in + n + ell_max) * dt)


def alg2_fit(orbit, n=1000, m=3, beta=0.9, ell=100, sigma_x=10.0, ridge_h=1e-5, sigma_z=10.0,
             alpha=1e-6, noise_sigma=0.0, rng=None, ridge_grid=None, krr_grid=None, burn_in=300):
    """Algorithm 2 as in nb2: data are the N = n + ell orbit points after the burn-in, x^(j), j = 1..N.

    The output h(x) = x_2 (plus white noise of s.d. ``noise_sigma``) is interpolated at these points by
    Wendland-kernel KRR (ridge ``ridge_h``, or chosen by 5-fold cross-validation from ``ridge_grid``);
    zeta_tilde at each data point is computed from the interpolant evaluated on its ell predecessors on the
    orbit; and zeta^dagger is learned by KRR (sigma_z, alpha, or chosen by 5-fold cross-validation from
    ``krr_grid = (alphas, sigmas)``). Returns the predictor, the training pairs (z, x) and the ridge used.
    """
    N = n + ell
    start = burn_in + 1
    pts = orbit[start:start + N]
    h = pts[:, 1].copy()
    if noise_sigma > 0:
        h = h + noise_sigma * rng.standard_normal(h.shape)
    G = wendland_matrix(pts, pts, sigma_x)
    if ridge_grid is not None:
        ridge_h = _cv_ridge(G, h, ridge_grid)
    c_h = np.linalg.solve(G + ridge_h * np.eye(N), h)
    h_hat = wendland_matrix(orbit[:start + N], pts, sigma_x) @ c_h      # interpolant on the orbit
    rows = (start + np.arange(N))[:, None] - np.arange(1, ell + 1)[None, :]
    z = h_hat[rows] @ history_weights(m, beta, ell).T
    if krr_grid is not None:
        from .kernels import cv_grid
        err = cv_grid(z, pts, krr_grid[0], krr_grid[1], n_folds=5, n_jobs=1)
        ia, js = np.unravel_index(np.argmin(err), err.shape)
        alpha, sigma_z = krr_grid[0][ia], krr_grid[1][js]
    pred = KRRPredictor.fit(z, pts, sigma_z, alpha)
    pred.alpha = alpha
    return pred, z, pts, ridge_h


def _cv_ridge(G, h, grid, n_folds=5, seed=0):
    n = len(h)
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, n_folds)
    errs = []
    for lam in grid:
        e = 0.0
        for val in folds:
            tr = np.setdiff1d(idx, val)
            c = krr_solve(G[np.ix_(tr, tr)], h[tr], lam)
            e += np.sum((G[np.ix_(val, tr)] @ c - h[val]) ** 2)
        errs.append(e / n)
    return grid[int(np.argmin(errs))]


def test_set(n_test: int = 20, seed: int = 2026, T: float = 20.0, dt: float = 0.01):
    """Test trajectories of Section 5: the first from (20, 20, 20), the others from random initial states."""
    from .systems import simulate_lorenz as _sim
    rt = np.random.default_rng(seed)
    x0 = np.vstack([[20.0, 20.0, 20.0],
                    np.c_[rt.uniform(-20, 20, (n_test - 1, 2)), rt.uniform(0, 40, n_test - 1)]])
    return _sim(x0, dt, T)


def closed_loop_mse(pred, X_test, m: int = 3, beta: float = 0.9, z0: float = 10.0, t0_index: int = 300,
                    y_noise=None):
    """MSE over t >= t0 of the KKL observer z_{t+1} = A z_t + b y_t, x_hat_t = pred(z_t), per test trajectory."""
    from .kkl import observer_matrices, run_observer
    A, b = observer_matrices(beta, m)
    out = []
    for i, X in enumerate(X_test):
        y = X[:, 1] if y_noise is None else X[:, 1] + y_noise[i]
        xe = pred(run_observer(y[:-1], A, b, np.full(m, z0)))
        d = xe[t0_index:] - X[t0_index:]
        out.append(np.sum(d ** 2) / d.shape[0])
    return np.array(out)
