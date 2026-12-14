"""Check the Python translation against the saved Matlab results.

Random sampling (Matlab ``rand`` vs NumPy) and ODE integration (ode45 with
default tolerances vs DOP853 with tight tolerances) cannot be reproduced
sample-by-sample, so each check feeds the SAME data saved by Matlab into the
Python routines and compares the outputs:

1. test1/test2/test3 KRR: coefficients and fitted values from Matlab's
   (z_KRR, x_KRR, alpha, sigma_z); the CV grid of test1 on Matlab's data.
2. Algorithm 3 from Lorenz_pseudo.mat (G, pefuns, res, lambda, x_data; p = 600):
   (a) Wendland Gram matrix G rebuilt from x_data;
   (b) observer data (z_KRR, c, x_pred_error) from Matlab's pseudoeigenfunctions,
       compared with test3.mat;
   (c) pseudoeigenfunctions recomputed by the Python ReducedResDMD (x_prev is
       reconstructed by integrating x_data one step backward, since it was not
       saved), compared with Matlab's residuals and functions.
3. comparison.m: observer states and estimates recomputed from Matlab's x_sim.

Usage: python verify_against_matlab.py --matlab-dir "<...>/Codes"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

from common import loadmat, n_jobs_default
from kklmp.kernels import KRRPredictor, cv_grid, gaussian_matrix, krr_solve, wendland_matrix
from kklmp.kkl import observer_matrices, run_observer, zeta_from_eigenvalues
from kklmp.resdmd import ReducedResDMD, kernel_matrices, candidate_eigenvalues, koopman_observer_data
from kklmp.riccati import raghavan_gain
from kklmp.systems import lorenz_backward, lorenz_rhs


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def check(label, value, tol):
    status = "OK  " if value <= tol else "DIFF"
    print(f"  [{status}] {label}: {value:.2e}")


def check_krr(name, d, ckey, wkey, rkey):
    z, x = d["z_KRR"], d["x_KRR"]
    G = gaussian_matrix(z, z, float(d[wkey]))
    c = krr_solve(G, x, float(d[rkey]))
    check(f"{name}: fitted values G c (rel. diff.)", rel(G @ c, G @ d[ckey]), 1e-8)
    check(f"{name}: coefficients c (rel. diff.)", rel(c, d[ckey]), 1e-5)
    return G, c


def matlab_observer_data(G, pefuns, lam, res, x_data, m=3, beta=0.9, ell=50):
    """Direct (full-matrix) translation of steps 2-3 of test3.m, for checking."""
    keep = res <= res.max()
    P, lam_cut = pefuns[:, keep], lam[keep]
    h_on = x_data[:, 1] @ P
    pick = np.arange(0, x_data.shape[0], 5)
    Psi = P.conj().T @ G @ P
    c_x = np.linalg.solve(Psi + 1e-4 * np.eye(P.shape[1]), (G[pick] @ P).conj().T)
    w = zeta_from_eigenvalues(lam_cut, m, beta, ell) * h_on[None, :]
    return x_data[pick], np.real((w @ c_x).T)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matlab-dir", type=Path, required=True,
                    help="folder with the Matlab .mat results (the Codes folder)")
    ap.add_argument("--skip-pseudo", action="store_true",
                    help="skip the checks that need Lorenz_pseudo.mat (93 MB)")
    ap.add_argument("--all-p", action="store_true",
                    help="also rerun Algorithm 3 on Matlab's snapshots for p = 800, 1000, 2000 "
                         "and compare with test3_<p>.mat (a few extra minutes)")
    ap.add_argument("--n-jobs", type=int, default=n_jobs_default())
    args = ap.parse_args()
    D = args.matlab_dir

    print("1. Kernel ridge regression")
    d1 = loadmat(D / "test1.mat")
    check_krr("test1", d1, "c_best", "width_z_best", "reg_KRR_best")
    errors = cv_grid(d1["z_KRR"], d1["x_KRR"], np.logspace(-4, -2, 5), np.logspace(-1, 2, 7),
                     n_jobs=args.n_jobs)
    i, j = np.unravel_index(np.argmin(errors), errors.shape)
    print(f"       test1 CV grid on Matlab data: min MSE = {errors.min():.3e} at "
          f"alpha = {np.logspace(-4, -2, 5)[i]:.0e}, sigma_z = {np.logspace(-1, 2, 7)[j]:.3g} "
          f"(Matlab chose alpha = {d1['reg_KRR_best']:.0e}, sigma_z = {d1['width_z_best']})")
    check_krr("test2", loadmat(D / "test2.mat"), "c", "width_z", "reg_KRR")
    d3 = loadmat(D / "test3.mat")
    G3, c3 = check_krr("test3 (p=600)", d3, "c", "width_z", "reg_KRR")
    xpe = np.sum((G3 @ c3 - d3["x_KRR"]) ** 2) / d3["x_KRR"].shape[0]
    check("test3: x_pred_error (rel. diff.)", rel(xpe, d3["x_pred_error"]), 1e-6)

    if not args.skip_pseudo:
        print("2. Algorithm 3 from Lorenz_pseudo.mat")
        t0 = time.perf_counter()
        P = sio.loadmat(D / "Lorenz_pseudo.mat")
        G, pefuns, x_data = P["G"], P["pefuns"], P["x_data"]
        res_m, lam = P["res"].ravel(), P["lambda"].ravel()
        print(f"       loaded in {time.perf_counter() - t0:.1f} s (M = {G.shape[0]}, p = {len(lam)})")
        G_py = wendland_matrix(x_data, x_data, 10.0)
        check("(a) Gram matrix G (max abs. diff.)", np.abs(G_py - G).max(), 1e-12)
        del G_py

        x_KRR, z_KRR = matlab_observer_data(G, pefuns, lam, res_m, x_data)
        check("(b) x_KRR vs test3.mat (max abs. diff.)", np.abs(x_KRR - d3["x_KRR"]).max(), 1e-12)
        # NOTE: ~0.8% here (and below) is expected: test3.mat and Lorenz_pseudo.mat
        # were saved by different Matlab runs; the same gap appears with the direct
        # full-matrix translation, and Python reproduces Matlab's pseudoeigenfunctions
        # themselves to ~1e-10 (check (c)).
        check("(b) z_KRR vs test3.mat (rel. diff.)", rel(z_KRR, d3["z_KRR"]), 2e-2)
        pred = KRRPredictor.fit(z_KRR, x_KRR, 10.0, 1e-4)
        xpe = np.sum((pred(z_KRR) - x_KRR) ** 2) / x_KRR.shape[0]
        check("(b) x_pred_error vs test3.mat (rel. diff.)", rel(xpe, d3["x_pred_error"]), 1e-3)

        print("       (c) recomputing pseudoeigenfunctions in Python ...")
        x_prev = lorenz_backward(x_data, 0.01)
        _, A, R = kernel_matrices(x_data, x_prev, 10.0)
        red = ReducedResDMD(G, A, R, 500)
        del A, R
        res_py, V = red.pseudoeigenfunctions(lam, n_jobs=args.n_jobs)
        print(f"       residuals: Matlab range [{res_m.min():.4f}, {res_m.max():.4f}], "
              f"Python range [{res_py.min():.4f}, {res_py.max():.4f}]")
        check("(c) residuals (max rel. diff.)", np.max(np.abs(res_py - res_m) / res_m), 1e-2)
        # alignment |<pf_py, pf_mat>_G| / (|pf_py|_G |pf_mat|_G), 1 = same function up to phase
        pf_py = red.full(V)
        num = np.abs(np.einsum("ip,ip->p", pf_py.conj(), G @ pefuns))
        den = np.sqrt(np.real(np.einsum("ip,ip->p", pf_py.conj(), G @ pf_py)) *
                      np.real(np.einsum("ip,ip->p", pefuns.conj(), G @ pefuns)))
        cosang = num / den
        print(f"       alignment with Matlab's pseudoeigenfunctions: median {np.median(cosang):.6f}, "
              f"min {cosang.min():.6f}")
        x_KRR2, z_KRR2, _ = koopman_observer_data(red, G, x_data, lam, res_py, V)
        check("(c) z_KRR from Python pseudoeigenfunctions vs test3.mat (rel. diff.)",
              rel(z_KRR2, d3["z_KRR"]), 5e-2)
        if args.all_p:
            for p in (800, 1000, 2000):
                f = D / f"test3_{p}.mat"
                if not f.exists():
                    continue
                dm = loadmat(f)
                lam_p = candidate_eigenvalues(p)
                res_p, V_p = red.pseudoeigenfunctions(lam_p, n_jobs=args.n_jobs, verbose=False)
                xK, zK, _ = koopman_observer_data(red, G, x_data, lam_p, res_p, V_p)
                pr = KRRPredictor.fit(zK, xK, 10.0, 1e-4)
                e = np.sum((pr(zK) - xK) ** 2) / len(xK)
                check(f"(d) p = {p}: z_KRR vs test3_{p}.mat (rel. diff.)", rel(zK, dm["z_KRR"]), 1e-6)
                check(f"(d) p = {p}: x_pred_error {e:.4f} vs Matlab {dm['x_pred_error']:.4f} (rel.)",
                      rel(e, dm["x_pred_error"]), 1e-6)
        del P, G, pefuns, pf_py

    print("3. comparison.m (from Matlab's x_sim)")
    C = loadmat(D / "Lorenz_observer_comparison.mat")
    x_sim = C["x_sim"]
    A, b = observer_matrices(0.9, 3)
    z_sim = run_observer(x_sim[:-1, 1], A, b, np.array([10.0, 10.0, 10.0]))
    check("z_sim (rel. diff.)", rel(z_sim, C["z_sim"]), 1e-12)
    preds = {"x_est1": KRRPredictor(d1["z_KRR"], d1["c_best"], float(d1["width_z_best"])),
             "x_est2": KRRPredictor(*(loadmat(D / "test2.mat")[k] for k in ("z_KRR", "c")), 10.0),
             "x_est3": KRRPredictor(d3["z_KRR"], d3["c"], 10.0)}
    d4 = loadmat(D / "test3_1000.mat")
    preds["x_est4"] = KRRPredictor(d4["z_KRR"], d4["c"], 10.0)
    for k, p in preds.items():
        check(f"{k} for t >= 1 (rel. diff.)", rel(p(C["z_sim"])[1:], C[k][1:]), 1e-8)
    L = raghavan_gain()
    x_lip = np.zeros_like(x_sim)
    for k in range(x_sim.shape[0] - 1):
        xe = x_lip[k]
        x_lip[k + 1] = xe + 0.01 * lorenz_rhs(xe) + L * (x_sim[k, 1] - xe[1])
    check("x_est_LIP (rel. diff.)", rel(x_lip, C["x_est_LIP"]), 1e-6)
    idx = slice(300, None)
    print("       MSE over t >= 3 recomputed from the Matlab trajectories:")
    for k in ("x_est1", "x_est2", "x_est3", "x_est4", "x_est_LIP"):
        print(f"         {k:10s} {np.sum((C[k][idx] - x_sim[idx]) ** 2) / x_sim[idx].shape[0]:.4f}")


if __name__ == "__main__":
    main()
