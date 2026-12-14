"""Algorithm 2 (single long orbit) on the Lorenz system -- translation of test2.m.

Steps
1. One orbit from x0 = (5, 5, 5): 300 burn-in steps followed by n = 1000 + ell
   steps (dt = 0.01, ell = 52).
2. Kernel interpolation h_hat of h(x) = x_2 on the last n orbit points
   (Wendland kernel, sigma_x = 10, ridge 1e-5).
3. Truncated zeta at the last n orbit points, using h_hat evaluated on the
   orbit history (m = 3, beta = 0.9).
4. KRR of zeta_dagger (Gaussian kernel, sigma_z = 10, alpha = 1e-4).

Output: results/test2.mat with x_KRR, z_KRR, reg_KRR, width_z, c, and figures.

Efficiency: test2.m evaluates h_hat(orbit point) inside four nested loops
(k, j, t, i), i.e. O(m n ell n) kernel evaluations.  Here h_hat is evaluated
ONCE at every orbit point (one n_orbit x n kernel matrix-vector product), and
zeta is a single matrix product with the history weights -- same numbers.

Usage: python test2.py
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

from common import savefig, savemat
from kklmp.kernels import gaussian_matrix, krr_solve, wendland_matrix
from kklmp.kkl import history_weights
from kklmp.systems import simulate_lorenz


def main():
    x0 = np.array([5.0, 5.0, 5.0])
    l, m, dt, beta = 52, 3, 0.01, 0.9
    n = 1000 + l

    # 1. Sampling ---------------------------------------------------------
    t0 = time.perf_counter()
    orbit = simulate_lorenz(x0, dt, (300 + n) * dt)  # (301 + n, 3)
    N = orbit.shape[0]
    print(f"[1] simulated orbit of {N} points: {time.perf_counter() - t0:.1f} s")
    fig = plt.figure(figsize=(5, 4)); ax = fig.add_subplot(projection="3d")
    ax.scatter(*orbit[-1001:].T, s=2, c="b")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("$x_3$")
    savefig(fig, "test2_orbit")

    # 2. Kernel interpolation of h ------------------------------------------
    x_KRR = orbit[-n:]
    width_x = 10.0
    h_data = x_KRR[:, 1]
    G_x = wendland_matrix(x_KRR, x_KRR, width_x)
    c_h = np.linalg.solve(G_x + 1e-5 * np.eye(n), h_data)
    h_pred = G_x @ c_h
    print(f"[2] interpolation MSE of h: {np.mean((h_data - h_pred) ** 2):.3e}")
    I = np.argsort(h_data)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(h_data[I], h_pred[I], s=8, c="b")
    lims = [h_data[I[0]] - 5, h_data[I[-1]] + 5]; ax.plot(lims, lims, "k")
    ax.set_xlabel("$h(x)$"); ax.set_ylabel(r"$\hat{h}(x)$")
    savefig(fig, "test2_h_interpolate")

    # 3. zeta on the orbit ----------------------------------------------------
    # h_hat at every orbit point (index 0..N-1)
    h_hat_orbit = wendland_matrix(orbit, x_KRR, width_x) @ c_h
    # sample j (0-based, x_KRR[j] = orbit[N-n+j]); history s = 1..l:
    # h_hat(orbit[N-n+j-s])  (test2.m: orbit(end-n+j-k-t-1), s = k+t+1)
    rows = (N - n + np.arange(n))[:, None] - np.arange(1, l + 1)[None, :]
    H = h_hat_orbit[rows]  # (n, l)
    z_KRR = H @ history_weights(m, beta, l).T

    # 4. KRR for the observer -------------------------------------------------
    reg_KRR, width_z = 1e-4, 10.0
    G_z = gaussian_matrix(z_KRR, z_KRR, width_z)
    c = krr_solve(G_z, x_KRR, reg_KRR)
    x_pred = G_z @ c
    print(f"[4] KRR training MSE: {np.sum((x_pred - x_KRR) ** 2) / n:.3e}")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
    for k in range(3):
        axs[k].scatter(x_KRR[:, k], x_pred[:, k], s=6)
        lims = [x_KRR[:, k].min() - 2.5, x_KRR[:, k].max() + 2.5]; axs[k].plot(lims, lims, "k")
        axs[k].set_xlabel(f"$x_{k + 1}$")
        axs[k].set_ylabel(fr"$\widehat{{\zeta_{k + 1}^\dagger}}(\tilde{{\zeta}})$")
    savefig(fig, "test2_KRR")

    savemat("test2", x_KRR=x_KRR, z_KRR=z_KRR, reg_KRR=reg_KRR, width_z=width_z, c=c)


if __name__ == "__main__":
    main()
