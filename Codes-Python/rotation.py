"""KKL observer for the planar system with a limit cycle -- translation of rotation.m.

Continuous-time dynamics  dx/dt = (1 + a - a|x|^2) x + c J x  (a = 0.2, c = 0.25),
sampled with period 1; output y = 2 x_1; second-order KKL observer with
beta = 0.95; the inverse map zeta_dagger is known in closed form on the limit
cycle (Vandermonde structure of the eigenvalues exp(+-ic)).

NOTE on a line of rotation.m: ``x_rec(1, :) = zeta_dag(z)'`` overwrites the
initial TRUE state with the initial estimate (most likely ``x_est_rec`` was
intended).  By default this script implements the intended behaviour; pass
``--matlab-compat`` to reproduce the Matlab line exactly (this changes the
true trajectory and hence the figure).

Usage: python rotation.py [--matlab-compat]
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import savefig
from kklmp.systems import rotation_forward


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matlab-compat", action="store_true")
    args = ap.parse_args()

    a, c, b = 0.2, 0.25, 0.95
    z = np.array([1.0, 0.5]); x = np.array([1.25, 1.25])
    h = lambda xx: 2 * xx[0]  # noqa: E731
    vdm1 = (1 - b) / (np.exp(1j * c) - b)
    vdm2 = (1 - b) / (np.exp(-1j * c) - b)
    vdm = np.array([[vdm1, vdm2], [vdm1**2, vdm2**2]])
    Tm = np.array([[1, 1], [1 / 1j, -1 / 1j]]) / 2

    def zeta_dag(zz):
        return np.real(Tm @ np.linalg.solve(vdm, zz))

    A = np.array([[b, 0], [1 - b, b]]); B = np.array([1 - b, 0])

    T = 150
    z_rec = np.zeros((T + 1, 2)); z_rec[0] = z
    x_rec = np.zeros((T + 1, 2)); x_rec[0] = x
    y_rec = np.zeros(T + 1); y_rec[0] = h(x)
    x_est_rec = np.zeros((T + 1, 2))
    if args.matlab_compat:
        x_rec[0] = zeta_dag(z)
    else:
        x_est_rec[0] = zeta_dag(z)
    for k in range(T):
        x_rec[k + 1] = rotation_forward(x_rec[k], a, c)
        y_rec[k + 1] = h(x_rec[k + 1])
        z_rec[k + 1] = A @ z_rec[k] + B * y_rec[k]
        x_est_rec[k + 1] = zeta_dag(z_rec[k + 1])

    fig, axs = plt.subplots(1, 2, figsize=(9, 3), constrained_layout=True)
    for i in range(2):
        axs[i].plot(np.arange(T + 1), x_rec[:, i], "k", label=f"$x_{i + 1}$")
        axs[i].plot(np.arange(T + 1), x_est_rec[:, i], "r", label=fr"$\hat{{x}}_{i + 1}$")
        axs[i].set_xlabel("$t$"); axs[i].set_ylabel(f"$x_{i + 1}$"); axs[i].legend()
    savefig(fig, "rotation")


if __name__ == "__main__":
    main()
