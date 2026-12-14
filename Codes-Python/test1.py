"""Algorithm 1 (sampled backward histories) on the Lorenz system -- translation of test1.m.

Steps
1. Sample n points on the Lorenz attractor: uniform initial conditions on
   [-5, 5]^3 (as in test1.m), simulate 3.0 time units, keep the last 101 points
   of each orbit (the last point is the sample, the earlier ones its history).
2. Truncated zeta for ell in {10, 25, 50, 75, 100} (m = 3, beta = 0.9, h = x_2).
3. KRR of zeta_dagger (ell = 50) with a 5-fold CV grid search over
   (alpha, sigma_z), then the final fit with the best hyperparameters.

Output: results/test1.mat with x_KRR, z_KRR, reg_KRR_best, width_z_best, c_best
(+ the CV error grid), and figures/test1_*.pdf.

Usage: python test1.py [--n 1000] [--seed 0] [--n-jobs N]
"""

from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from common import n_jobs_default, savefig, savemat
from kklmp.kernels import cv_grid, gaussian_matrix, krr_solve
from kklmp.kkl import zeta_from_history
from kklmp.systems import simulate_lorenz


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1000, help="sample size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=n_jobs_default())
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n, m, beta, dt = args.n, 3, 0.9, 0.01

    # 1. Sampling ---------------------------------------------------------
    t0 = time.perf_counter()
    X0 = (2 * rng.random((n, 3)) - 1) * 5
    orbits = simulate_lorenz(X0, dt, 3.0)[:, -101:, :]  # (n, 101, 3)
    print(f"[1] simulated {n} orbits: {time.perf_counter() - t0:.1f} s")

    fig = plt.figure(figsize=(5, 4))
    ax = fig.add_subplot(projection="3d")
    cols = np.tile(np.arange(101) / 100, n)
    ax.scatter(*orbits.reshape(-1, 3).T, s=1, c=cols)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("$x_3$")
    savefig(fig, "test1_samples")

    # 2. zeta values for several truncation lengths ------------------------
    # history H[i, s-1] = h(f^{-s}(x^(i))) = x_2 at s steps before the end
    H = orbits[:, -2::-1, 1]  # (n, 100): s = 1..100
    l_range = [10, 25, 50, 75, 100]
    z = {l: zeta_from_history(H, m, beta, l) for l in l_range}

    fig, axs = plt.subplots(1, m, figsize=(10, 3), constrained_layout=True)
    for k in range(m):
        for l in l_range:
            axs[k].plot(np.arange(1, n + 1), np.sort(z[l][:, k]), label=fr"$\ell = {l}$")
        axs[k].set_xlabel("Sample"); axs[k].set_ylabel(fr"$\tilde{{z}}_{k}$")
        axs[k].legend(loc="lower right")
    savefig(fig, "test1_tildez")

    # 3. KRR for the pseudo-inverse with CV grid search ---------------------
    z_KRR, x_KRR = z[50], orbits[:, -1, :]
    reg_KRR_range = np.logspace(-4, -2, 5)
    width_z_range = np.logspace(-1, 2, 7)
    t0 = time.perf_counter()
    errors = cv_grid(z_KRR, x_KRR, reg_KRR_range, width_z_range, n_folds=5,
                     n_jobs=args.n_jobs)
    print(f"[3] CV grid ({errors.size} pairs x 5 folds): {time.perf_counter() - t0:.1f} s")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(np.log10(errors), origin="upper", aspect="auto",
                   extent=[np.log10(width_z_range[0]), np.log10(width_z_range[-1]),
                           np.log10(reg_KRR_range[-1]), np.log10(reg_KRR_range[0])])
    fig.colorbar(im); ax.set_xlabel(r"$\log_{10}\sigma_z$"); ax.set_ylabel(r"$\log_{10}\alpha$")
    ax.set_title(r"$\log_{10}\mathrm{MSE}$")
    savefig(fig, "test1_cv")

    # NOTE: test1.m selects the best alpha by mod(I, 5), which fails when the
    # best alpha is the last one (index 0); unravel_index is the intended rule.
    i_best, j_best = np.unravel_index(np.argmin(errors), errors.shape)
    reg_KRR_best, width_z_best = reg_KRR_range[i_best], width_z_range[j_best]
    print(f"    best alpha = {reg_KRR_best:.1e}, sigma_z = {width_z_best:.3g}, "
          f"CV MSE = {errors[i_best, j_best]:.3e}")
    c_best = krr_solve(gaussian_matrix(z_KRR, z_KRR, width_z_best), x_KRR, reg_KRR_best)

    savemat("test1", x_KRR=x_KRR, z_KRR=z_KRR, reg_KRR_best=reg_KRR_best,
            width_z_best=width_z_best, c_best=c_best, errors=errors,
            reg_KRR_range=reg_KRR_range, width_z_range=width_z_range)


if __name__ == "__main__":
    main()
