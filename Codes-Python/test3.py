"""Algorithm 3 (snapshot pairs, pseudoeigenfunctions) on the Lorenz system -- translation of test3.m.

Steps
1. 250 trajectories from uniform initial conditions on [-25,25]^2 x [0,50],
   3 time units of burn-in, then 20 steps: M = 5000 snapshot pairs
   (x_prev, x_data = f(x_prev)).
2. Kernel matrices (Wendland, sigma_x = 10) for the backward dynamics, rank-r
   reduction (r = 500), and pseudoeigenfunctions for p candidate eigenvalues
   equally spaced on the arc |arg(lambda)| < pi/2 (as in test3.m); residual
   threshold = max(res) (i.e., all retained, as in test3.m).
3. Projection of the kernel sections at every 5th snapshot (n = 1000) onto the
   pseudoeigenfunctions, and the truncated zeta (m = 3, beta = 0.9, ell = 50).
4. KRR of zeta_dagger (Gaussian, sigma_z = 10, alpha = 1e-4).

Output: results/test3_<p>.mat with x_KRR, z_KRR, reg_KRR, width_z, c, lambda,
x_pred_error, p (+ res); optionally the pseudoeigenfunctions (--save-pefuns).

Usage: python test3.py [--p 2000] [--r 500] [--n-jobs N] [--seed 1] [--save-pefuns]
       python test3.py --p 600 1000      (several p reuse the same kernel matrices)
"""

from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

from common import n_jobs_default, savefig, savemat
from kklmp.kernels import gaussian_matrix, krr_solve
from kklmp.resdmd import (ReducedResDMD, candidate_eigenvalues, kernel_matrices,
                          koopman_observer_data)
from kklmp.systems import sample_snapshots


def observer_data(red, G, x_data, lam, res, V, **kw):
    """Kept for backward compatibility; see kklmp.resdmd.koopman_observer_data."""
    return koopman_observer_data(red, G, x_data, lam, res, V, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p", type=int, nargs="+", default=[2000],
                    help="number(s) of candidate eigenvalues")
    ap.add_argument("--r", type=int, default=500, help="reduced rank")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-jobs", type=int, default=n_jobs_default())
    ap.add_argument("--save-pefuns", action="store_true",
                    help="also save the M x p pseudoeigenfunction coefficients")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # 1. Sampling ---------------------------------------------------------
    t0 = time.perf_counter()
    x_prev, x_data = sample_snapshots(rng)
    print(f"[1] {x_data.shape[0]} snapshot pairs: {time.perf_counter() - t0:.1f} s")
    fig = plt.figure(figsize=(5, 4)); ax = fig.add_subplot(projection="3d")
    ax.scatter(*x_data.T, s=1, c="b"); ax.scatter(*x_prev.T, s=1, c="r")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("$x_3$")
    savefig(fig, "test3_snapshots")

    # 2. Kernel matrices and rank-r reduction (once for all p) ---------------
    t0 = time.perf_counter()
    G, A, R = kernel_matrices(x_data, x_prev, width=10.0)
    print(f"[2] kernel matrices: {time.perf_counter() - t0:.1f} s")
    red = ReducedResDMD(G, A, R, args.r)
    del A, R

    for p in args.p:
        print(f"--- p = {p} ---")
        lam = candidate_eigenvalues(p)
        res, V = red.pseudoeigenfunctions(lam, n_jobs=args.n_jobs)

        # 3. KRR data -----------------------------------------------------
        t0 = time.perf_counter()
        x_KRR, z_KRR, p_cut = observer_data(red, G, x_data, lam, res, V)
        print(f"[3] projection and zeta ({p_cut} functions kept): "
              f"{time.perf_counter() - t0:.1f} s")

        # 4. KRR for the observer ---------------------------------------------
        reg_KRR, width_z = 1e-4, 10.0
        n = x_KRR.shape[0]
        G_z = gaussian_matrix(z_KRR, z_KRR, width_z)
        c = krr_solve(G_z, x_KRR, reg_KRR)
        x_pred = G_z @ c
        x_pred_error = np.sum((x_pred - x_KRR) ** 2) / n
        print(f"[4] KRR training MSE: {x_pred_error:.3e}")

        fig, axs = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
        for k in range(3):
            axs[k].scatter(x_KRR[:, k], x_pred[:, k], s=6)
            lims = [x_KRR[:, k].min() - 2.5, x_KRR[:, k].max() + 2.5]; axs[k].plot(lims, lims, "k")
            axs[k].set_xlabel(f"$x_{k + 1}$")
            axs[k].set_ylabel(fr"$\widehat{{\zeta_{k + 1}^\dagger}}(\tilde{{\zeta}})$")
        savefig(fig, f"test3_KRR_p{p}")

        extra = {"pefuns": red.full(V)} if args.save_pefuns else {}
        savemat(f"test3_{p}", x_KRR=x_KRR, z_KRR=z_KRR, reg_KRR=reg_KRR,
                width_z=width_z, c=c, x_pred_error=x_pred_error, p=p,
                res=res, **{"lambda": lam}, **extra)


if __name__ == "__main__":
    main()
