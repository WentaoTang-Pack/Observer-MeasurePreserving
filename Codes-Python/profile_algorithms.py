"""Run time, peak memory and conditioning of Algorithms 1-3 at the settings of Section 5.

Usage:  python profile_algorithms.py {1,2,3} [--p 1000] [--threads N]

Each algorithm is run in its own process (nb6 starts one per algorithm), so that the
peak resident memory (ru_maxrss) refers to that algorithm alone. Data generation
(simulation of the Lorenz system) is timed separately from the offline training.
Prints one line of JSON.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kklmp.kernels import KRRPredictor, gaussian_matrix, krr_solve, wendland_matrix  # noqa: E402
from kklmp.kkl import history_weights, observer_matrices, run_observer, zeta_from_history  # noqa: E402
from kklmp.systems import sample_snapshots, simulate_lorenz  # noqa: E402

DT, BETA, M, ELL = 0.01, 0.9, 3, 100
try:   # KRR hyperparameters tuned in nb1
    import scipy.io as _sio
    _t1 = _sio.loadmat(Path(__file__).resolve().parent / "results" / "test1.mat", squeeze_me=True)
    SIGMA_Z, ALPHA = float(_t1["width_z_best"]), float(_t1["reg_KRR_best"])
except (FileNotFoundError, KeyError):
    SIGMA_Z, ALPHA = 10.0, 1e-6


def peak_mb():
    """Peak resident memory of this process in MB (VmHWM on Linux; ru_maxrss elsewhere).

    ru_maxrss is not used on Linux because it can carry over the peak of the parent process
    across fork/exec (e.g. when started from a Jupyter kernel).
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform.startswith("linux") else r / 1024.0**2   # macOS: bytes


def online_cost(pred, n_steps=2000):
    y = simulate_lorenz(np.array([20.0, 20.0, 20.0]), DT, n_steps * DT)[:, 1]
    A, b = observer_matrices(BETA, M)
    z = np.array([10.0, 10.0, 10.0])
    t0 = time.perf_counter()
    for t in range(n_steps):
        pred(z)
        z = A @ z + b * y[t]
    return (time.perf_counter() - t0) / n_steps


def alg1():
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    orbits = simulate_lorenz((2 * rng.random((1000, 3)) - 1) * 15, DT, 3.0)[:, -151:, :]
    t_data = time.perf_counter() - t0
    t0 = time.perf_counter()
    z = zeta_from_history(orbits[:, -2::-1, 1], M, BETA, ELL); x = orbits[:, -1, :]
    G = gaussian_matrix(z, z, SIGMA_Z)
    c = krr_solve(G, x, ALPHA)
    t_off = time.perf_counter() - t0
    pred = KRRPredictor(z, c, SIGMA_Z)
    return dict(n=len(x), t_data=t_data, t_offline=t_off, cond_Gk=float(np.linalg.cond(G + ALPHA * np.eye(len(x)))),
                online=online_cost(pred))


def alg2():
    ell, n = ELL, 1000 + ELL
    t0 = time.perf_counter()
    orbit = simulate_lorenz(np.array([5.0, 5.0, 5.0]), DT, (300 + n) * DT)
    t_data = time.perf_counter() - t0
    t0 = time.perf_counter()
    x = orbit[-n:]
    Gx = wendland_matrix(x, x, 10.0)
    c_h = np.linalg.solve(Gx + 1e-5 * np.eye(n), x[:, 1])
    h_hat = wendland_matrix(orbit, x, 10.0) @ c_h
    rows = (orbit.shape[0] - n + np.arange(n))[:, None] - np.arange(1, ell + 1)[None, :]
    z = h_hat[rows] @ history_weights(M, BETA, ell).T
    G = gaussian_matrix(z, z, SIGMA_Z)
    c = krr_solve(G, x, ALPHA)
    t_off = time.perf_counter() - t0
    pred = KRRPredictor(z, c, SIGMA_Z)
    return dict(n=n, t_data=t_data, t_offline=t_off, cond_Gk=float(np.linalg.cond(G + ALPHA * np.eye(n))),
                cond_Gx=float(np.linalg.cond(Gx + 1e-5 * np.eye(n))), online=online_cost(pred))


def alg3(p, threads):
    from kklmp.resdmd import ReducedResDMD, candidate_eigenvalues, kernel_matrices, koopman_observer_data
    t0 = time.perf_counter()
    x_prev, x_data = sample_snapshots(np.random.default_rng(1))
    t_data = time.perf_counter() - t0
    times = {}
    t0 = time.perf_counter()
    G, A, R = kernel_matrices(x_data, x_prev, 10.0); times["kernel matrices"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    red = ReducedResDMD(G, A, R, 500); del A, R; times["rank-r reduction"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    lam = candidate_eigenvalues(p)
    res, V = red.pseudoeigenfunctions(lam, n_jobs=threads, verbose=False); times["eigenproblems"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    xK, zK, _ = koopman_observer_data(red, G, x_data, lam, res, V, m=M, beta=BETA, ell=ELL)
    try:   # KRR hyperparameters of Algorithm 3 (chosen by cross-validation in nb3)
        import scipy.io as _sio
        _t3 = _sio.loadmat(Path(__file__).resolve().parent / "results" / f"test3_{p}.mat", squeeze_me=True)
        s3, a3 = float(_t3["width_z"]), float(_t3["reg_KRR"])
    except (FileNotFoundError, KeyError):
        s3, a3 = SIGMA_Z, ALPHA
    Gz = gaussian_matrix(zK, zK, s3); c = krr_solve(Gz, xK, a3); times["observer data + KRR"] = time.perf_counter() - t1
    t_off = time.perf_counter() - t0
    s = np.linalg.eigvalsh(G)[::-1]
    pred = KRRPredictor(zK, c, s3)
    return dict(n=len(xK), M=len(x_data), p=p, t_data=t_data, t_offline=t_off, breakdown=times,
                cond_Gk=float(np.linalg.cond(Gz + a3 * np.eye(len(xK)))),
                cond_Gx=float(s[0] / max(s[-1], np.finfo(float).tiny)), cond_Gx_rank500=float(s[0] / s[499]),
                online=online_cost(pred))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("alg", type=int, choices=[1, 2, 3])
    ap.add_argument("--p", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    out = {1: alg1, 2: alg2, 3: lambda: alg3(a.p, a.threads)}[a.alg]()
    out["peak_MB"] = peak_mb()
    out["alg"] = a.alg
    print(json.dumps(out))
