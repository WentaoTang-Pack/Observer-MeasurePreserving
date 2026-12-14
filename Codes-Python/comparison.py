"""Closed-loop comparison of the observers on the Lorenz system -- translation of comparison.m.

Observers
* Alg. 1, Alg. 2, Alg. 3 (two values of p): the deep KKL filter
  z_{t+1} = A z_t + b y_t followed by the learned map x_hat = zeta_dagger_hat(z).
* "Model-based" (Raghavan/Lipschitz-type Luenberger observer, x_est_LIP):
  forward-Euler copy of the model plus output injection with a gain from the
  Riccati equation solved by icare in comparison.m.

The test trajectory starts at x = (20, 20, 20) with z = (10, 10, 10); the MSE
is averaged over t >= 3 (index 300 onward), as in comparison.m.

Efficiency: the KKL filter does not depend on the estimates, so it is run once
and the learned maps are evaluated on all 2001 observer states in one batched
kernel evaluation each (instead of one call per time step).

Usage: python comparison.py [--dir results] [--p3 600] [--p4 1000]
       (--dir can point to a folder with the Matlab .mat files as well:
        test1.mat, test2.mat, and test3_<p>.mat or test3.mat for p = 600)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, loadmat, savefig, savemat
from kklmp.kernels import KRRPredictor
from kklmp.kkl import observer_matrices, run_observer
from kklmp.riccati import raghavan_gain  # noqa: F401  (re-exported)
from kklmp.systems import lorenz_rhs, simulate_lorenz


def load_predictor(path: Path, coef_key="c", width_key="width_z") -> KRRPredictor:
    d = loadmat(path)
    return KRRPredictor(d["z_KRR"], d[coef_key], float(d[width_key]))


def find_test3(folder: Path, p: int) -> Path:
    for name in (f"test3_{p}.mat", "test3.mat"):
        f = folder / name
        if f.exists() and (name != "test3.mat" or int(loadmat(f)["p"]) == p):
            return f
    raise FileNotFoundError(f"no test3 result for p = {p} in {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, default=RESULTS)
    ap.add_argument("--p3", type=int, default=600)
    ap.add_argument("--p4", type=int, default=1000)
    ap.add_argument("--t-sim", type=float, default=20.0)
    args = ap.parse_args()

    pred1 = load_predictor(args.dir / "test1.mat", "c_best", "width_z_best")
    pred2 = load_predictor(args.dir / "test2.mat")
    pred3 = load_predictor(find_test3(args.dir, args.p3))
    pred4 = load_predictor(find_test3(args.dir, args.p4))

    dt, beta, m = 0.01, 0.9, 3
    A, b = observer_matrices(beta, m)
    L_rag = raghavan_gain(dt)
    C = np.array([0.0, 1.0, 0.0])

    # truth and outputs
    x_sim = simulate_lorenz(np.array([20.0, 20.0, 20.0]), dt, args.t_sim)
    T = x_sim.shape[0] - 1
    y = x_sim[:, 1]

    # KKL observers (filter once, then batched predictions)
    z_sim = run_observer(y[:-1], A, b, np.array([10.0, 10.0, 10.0]))
    x_est1, x_est2, x_est3, x_est4 = (p(z_sim) for p in (pred1, pred2, pred3, pred4))
    # (comparison.m uses predictor3 for x_est4 at t = 0 -- a typo, irrelevant for the MSE)

    # model-based observer (sequential); x_est_LIP(1) = 0 as in comparison.m
    x_est_LIP = np.zeros_like(x_sim)
    for k in range(T):
        xe = x_est_LIP[k]
        x_est_LIP[k + 1] = xe + dt * lorenz_rhs(xe) + L_rag * (y[k] - C @ xe)

    idx = slice(300, None)
    n_avg = x_sim[idx].shape[0]
    mse = {name: np.sum((xe[idx] - x_sim[idx]) ** 2) / n_avg for name, xe in
           [("Alg. 1", x_est1), ("Alg. 2", x_est2), (f"Alg. 3 (p={args.p3})", x_est3),
            (f"Alg. 3 (p={args.p4})", x_est4), ("Model-based", x_est_LIP)]}
    print("MSE over t >= 3:")
    for k, v in mse.items():
        print(f"  {k:22s} {v:10.4f}")
    print(f"  (variance of the true state: {np.sum(np.var(x_sim[idx], axis=0)):.2f})")

    savemat("Lorenz_observer_comparison", x_sim=x_sim, z_sim=z_sim, x_est1=x_est1,
            x_est2=x_est2, x_est3=x_est3, x_est4=x_est4, x_est_LIP=x_est_LIP)

    t = dt * np.arange(T + 1)
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    for k in range(3):
        ax = axs[k]
        ax.plot(t, x_sim[:, k], color="0.75", lw=3, label="Truth")
        ax.plot(t, x_est_LIP[:, k], "k", lw=0.5, label="Model-based")
        ax.plot(t, x_est1[:, k], "c", lw=0.5, label="Alg. 1")
        ax.plot(t, x_est2[:, k], "b", lw=0.5, label="Alg. 2")
        ax.plot(t, x_est3[:, k], "m", lw=0.5, label=f"Alg. 3 ($p={args.p3}$)")
        ax.plot(t, x_est4[:, k], "r", lw=0.5, label=f"Alg. 3 ($p={args.p4}$)")
        ax.set_ylabel(fr"$\hat{{x}}_{k + 1}(t)$")
        if k == 0:
            ax.legend(loc="upper right", ncol=6, fontsize=8)
    axs[-1].set_xlabel("$t$")
    savefig(fig, "Lorenz_observer")


if __name__ == "__main__":
    main()
