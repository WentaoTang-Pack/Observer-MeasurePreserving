# Codes-Python — data-driven KKL observers for measure-preserving systems

This folder is a Python translation of the Matlab codes in `../Codes`, used for the CACE manuscript *Data-Driven State Observers for Measure-Preserving Systems*. The algorithms are the same as in the Matlab version; only the implementation was changed for speed.

## Setup

```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib, joblib, threadpoolctl, sympy, scikit-learn
pip install jupyter                    # to run the notebooks
```

## Reproducing the numerical results of the revised manuscript (R1): notebooks

Open the notebooks **from this folder** and run them in order (nb0 → nb6) with *Run All*. Each one has a parameter cell at the top, shows its figures inline, saves them to `figures/` under the manuscript's figure names (`Lorenz_sample.pdf`, …; the manuscript includes these PDF files), and writes its results to `results/` (`.mat` files and `*_summary.json`). All random numbers are seeded, so a re-run gives the same numbers up to floating-point differences between machines.

| Notebook | Section / results of the revised manuscript | Run time (2 cores) |
|---|---|---|
| `nb0_rotation_example.ipynb` | Sec. 3: Fig. `rotation` | ~3 s |
| `nb1_algorithm1_many_orbits.ipynb` | Sec. 5.1: Figs. `Lorenz_sample`, `Lorenz_tildez`, `Lorenz_KRR_1`, `Lorenz_KRR_cv`; cross-validation; check of Assumption 4 with Table `tab:window` | ~15 s |
| `nb2_algorithm2_single_orbit.ipynb` | Sec. 5.2: Figs. `Lorenz_single_orbit`, `Lorenz_h_interpolate`, `Lorenz_KRR_2` | ~5 s |
| `nb3_algorithm3_snapshots.ipynb` | Sec. 5.2: Fig. `Lorenz_snapshots`, Tables `tab:p` and `tab:eres`, Fig. `Lorenz_KRR_3`; power spectrum of the output (choice of the arc of candidate eigenvalues) | ~5 min |
| `nb4_observer_comparison.ipynb` | Sec. 5.3: Fig. `Lorenz_observer`, Table `tab:comparison` (Algorithms 1–3, neural KKL, Lipschitz-based Luenberger observer, EKF, UKF), error decomposition | ~4 min |
| `nb5_noise_study.ipynb` | Sec. 5.4: Table `tab:noise`, Fig. `Lorenz_noise` | ~9 min |
| `nb6_sensitivity_and_cost.ipynb` | Sec. 5.5: Fig. `Lorenz_sensitivity`, variability of Algorithm 3 over snapshot sets, Table `tab:complexity` (via `profile_algorithms.py`) | ~7 min |

`nb4`–`nb6` read the results of `nb1`–`nb3` (and `nb5` the neural-network architecture selected in `nb4`), so run them in this order.

### Settings used in the revision (differences from the Matlab codes of the submitted version)

* **Algorithm 1:** initial states uniform in [-15, 15]³ (as stated in the manuscript; `test1.m` used [-5, 5]³, with which the samples only cover the outer parts of the two lobes); truncation length ℓ = 100 instead of 50 (the truncated weights are 0.11 for ℓ = 50 and 1.9e-3 for ℓ = 100); cross-validation grid α ∈ {1e-8, …, 1e-2}, which selects α = 1e-6, σ_z = 10.
* **Algorithm 2:** ℓ = 100; KRR hyperparameters from Algorithm 1.
* **Algorithm 3:** snapshots drawn by this code (`SNAPSHOT_SOURCE = "python"`); ℓ = 100; KRR hyperparameters chosen by cross-validation on the Algorithm-3 training pairs (α = 1e-2, σ_z = 10); results reported for p = 1000. The algorithm itself (kernel ResDMD with RKHS residuals, arc |arg λ| < π/2, rank-500 reduction, Tikhonov term 1e-4 on Ψ, every 5th snapshot for KRR) is unchanged.
* **Evaluation:** 20 test trajectories (seed 2026) of 20 time units, the first from (20, 20, 20); MSE over t ≥ 3, reported as mean ± s.d. over trajectories (`kklmp/pipelines.py: test_set, closed_loop_mse`).

### Modules added in the revision

* `kklmp/observers.py`: EKF (exact Jacobian of the RK4 map), UKF, Lipschitz-based Luenberger observer, neural KKL (scikit-learn MLP), noise and MSE helpers.
* `kklmp/pipelines.py`: Algorithms 1 and 2 as functions of their hyperparameters (used by `nb5`, `nb6`), truncation weights, test set.
* `kklmp/plotting.py`: figure style (sizes for the 6.5-in text width; colour-blind-safe colours).
* `kklmp/systems.py: backward_jacobians`: Jacobians of f^{-s} along recorded orbits (forward variational equation), used for the check of Assumption 4.
* `profile_algorithms.py`: run time, peak memory (VmHWM) and condition numbers of each algorithm in a separate process.

## Running the scripts (command line; settings of the submitted version)

```bash
python test1.py                      # ~3 s of computation (+ plotting)
python test2.py                      # ~2 s
python test3.py --p 600 1000 2000    # several p values reuse one set of kernel matrices
python comparison.py                 # uses results/test1.mat, test2.mat, test3_600.mat, test3_1000.mat
python rotation.py
python verify_against_matlab.py --matlab-dir ../Codes [--all-p]
```

`comparison.py --dir ../Codes` runs the comparison on the Matlab `.mat` files instead. Use `--p3`/`--p4` to choose which two Algorithm 3 results are compared. All scripts accept `--help`.

## What was made faster

1. **Algorithm 3: the rank-r reduction is computed once.** `pseudoeigenfunction.m` recomputed `eigs(G, 500)` on the 5000×5000 Gram matrix, together with the reduced matrices A₂ and R₂, *for every candidate eigenvalue* (600–2000 times), although none of these depend on λ. `ReducedResDMD` computes them once, which takes about 16 s.
2. **Algorithm 3: the λ-loop runs in parallel.** Each λ only needs the smallest eigenpair of a 500×500 Hermitian matrix, solved with `eigh(..., subset_by_index=[0,0])`. The p eigenproblems run in parallel threads (LAPACK releases the GIL), with BLAS pinned to one thread per worker. Each problem takes about 50 ms on one core, so the wall time is roughly 0.05·p / (number of cores) seconds. A warm-started iterative solver (LOBPCG) was tested and was 4× *slower*, because the smallest eigenvalues are tightly clustered (about 400 iterations per λ).
3. **Algorithm 3: post-processing uses reduced coordinates.** The normalization `pefun'*G*pefun`, the Gram matrix `Psi = pefuns'*G*pefuns`, and the products `G_KRR*pefuns` and `h'*pefuns` are evaluated in the r-dimensional reduced basis. They are algebraically identical to the Matlab expressions, and the M×p matrix of pseudoeigenfunctions is never formed unless `--save-pefuns` is given.
4. **Algorithm 2: ĥ is evaluated once per orbit point.** `test2.m` evaluated the interpolant ĥ inside four nested loops (k, j, t, i). Here it is evaluated once at every orbit point, and ζ is then a single matrix product with the history weights.
5. **Vectorized everywhere.** Kernel matrices use `cdist` instead of double loops. KRR uses a Cholesky solve. The CV grid reuses one distance matrix and runs in parallel. Learned maps are evaluated in batches over all time steps.
6. **Simulation.** Each orbit is a single `solve_ivp` call (DOP853, rtol = atol = 1e-9), instead of one `ode45` call per sampling step. Many orbits are integrated together as one stacked ODE: 1000 orbits of 3 time units take about 0.1 s. Measured accuracy after 3 time units is about 5e-7, far tighter than `ode45` with default tolerances.

Measured on a 2-core sandbox (expect proportionally faster times on more cores):

| step | time |
|---|---|
| test1 (simulation + 35×5 CV fits + final fit) | ~3 s |
| test2 | ~2 s |
| test3: kernel matrices / rank-500 reduction | 3.5 s / 16 s |
| test3: pseudoeigenfunctions, p = 600 / 1000 / 2000 | 30 / 51 / 102 s |
| comparison (20 time units) | ~1 s |

## Verification against the Matlab results

`verify_against_matlab.py` gives the saved Matlab data to the Python routines and compares the outputs. Sample-by-sample agreement of from-scratch runs is impossible, because Matlab's `rand` and `ode45` cannot be reproduced exactly. All checks pass:

* **KRR (test1, test2, test3):** coefficients agree with Matlab to about 1e-10 (relative).
* **Cross-validation:** the CV grid on Matlab's test1 data reproduces the minimum MSE of 7.375e-5 at α = 1e-4, σ_z = 10.
* **Wendland Gram matrix:** identical to Matlab's to 1e-15.
* **Pseudoeigenfunctions (p = 600):** residuals agree to 1e-10, and the functions coincide with Matlab's up to phase (G-inner-product alignment = 1.000000).
* **Algorithm 3 on Matlab's snapshots:** p = 800, 1000 and 2000 (option `--all-p`) reproduce `z_KRR` and `x_pred_error` of `test3_<p>.mat` to about 1e-10.
* **`comparison.m`:** all five estimate trajectories are reproduced to about 1e-11 from Matlab's `x_sim`.
* **Known exception:** `test3.mat` (p = 600) differs by 0.8% in `z_KRR` from what Matlab's own saved `Lorenz_pseudo.mat` produces, and the full-matrix direct translation shows the same gap. The two files were evidently saved from different runs, so this is not a translation issue.

## Translation notes (behaviour kept unless stated; for the revision)

* **Algorithm 3 results depend strongly on the random snapshot set.** From-scratch Python runs give a KRR training MSE of 12.3 / 9.1 / 7.8 for p = 600 / 1000 / 2000, against 18.6 / 4.0 / 4.1 in the saved Matlab runs. The closed-loop MSE for p = 1000 is 31.5 here against 17.3 in Matlab. On Matlab's own snapshots the Python code reproduces Matlab exactly, so the difference is sample-to-sample variability. This is relevant to the reviewers' requests for averages over repeated runs.
* **Algorithm 3 is very sensitive to the 1e-4 regularization of `Psi`:** using 1e-5 instead changes `z_KRR` by about 12%.
* **Sampling box in `test1.m`:** initial conditions are drawn from [-5, 5]³ in the code, whereas the manuscript says [-15, 15]³. The notebooks of the revision use [-15, 15]³.
* **Eigenvalue arc in `test3.m`:** candidate eigenvalues lie on the arc |arg λ| < π/2 only. The residual threshold is `max(res)`, so every function is kept. The KRR uses every 5th snapshot.
* **Best-α index in `test1.m`:** the selection `reg_KRR_range(mod(I, 5))` fails when the best α is the last grid value. `np.unravel_index` is used instead, which gives the same choice in all other cases.
* **`comparison.m`:** `x_est4(1)` uses `predictor3` (a typo). It only affects t = 0, which is outside the MSE window, and is not reproduced here. The model-based observer starts at x̂ = 0, as in Matlab. The EKF (`L_lin.m`) is not used in `comparison.m`. It is translated in `kklmp/riccati.py: ekf_gain_lin`, keeping its Jacobian expression unchanged; that expression differs from the exact Lorenz Jacobian in the third row.
* **Snapshot figure in `test3.m`:** successors are plotted in blue and predecessors in red; the caption of the revised manuscript states this.
* **`rotation.m`:** the line `x_rec(1,:) = zeta_dag(z)'` overwrites the initial *true* state, where `x_est_rec` was most likely intended. `rotation.py` implements the intended version, and `--matlab-compat` reproduces the Matlab line.
