"""Kernelized ResDMD and pseudoeigenfunctions (Algorithm 3).

Translation of ``generate_matrices_kernelized.m`` and ``pseudoeigenfunction.m``
(Conradie et al.'s SpecRKHS code) as used in ``test3.m``.

Setting
-------
Snapshot pairs (x_prev^(i), x_data^(i)) with x_data^(i) = f(x_prev^(i)).  For the
backward (Perron--Frobenius) analysis in the manuscript, the kernel matrices are

    G[i, j] = varkappa(x_data_i, x_data_j),
    A[i, j] = varkappa(x_data_i, x_prev_j),
    R[i, j] = varkappa(x_prev_i, x_prev_j),

and for a candidate eigenvalue lambda the (squared) residual of a function with
coefficient vector v (in the reduced basis below) is v^H T(lambda) v with

    T(lambda) = R2 - lambda A2^T - conj(lambda) A2 + |lambda|^2 I.

Rank-r reduction (as in pseudoeigenfunction.m): G = U S U^T (top-r eigenpairs),
A2 = S^{-1/2} U^T A U S^{-1/2},  R2 = S^{-1/2} U^T R U S^{-1/2}.  The
pseudoeigenfunction for lambda is the eigenvector of the smallest eigenvalue of
the r x r Hermitian matrix T(lambda); its full coefficient vector (w.r.t. the
kernel sections varkappa(x_data_i, .)) is U S^{-1/2} v, and its residual is
sqrt(lambda_min(T)).

Efficiency notes (relative to the Matlab code)
----------------------------------------------
1. ``pseudoeigenfunction.m`` recomputes ``eigs(G, r)`` and the reduced matrices
   A2, R2 for EVERY candidate eigenvalue (p = 600..2000 times on a 5000 x 5000
   matrix).  These do not depend on lambda; here they are computed ONCE
   (class ``ReducedResDMD``).  This alone removes the dominant cost.
2. The p independent r x r Hermitian eigenproblems are solved in parallel
   threads (LAPACK releases the GIL), with BLAS limited to one thread per
   worker to avoid oversubscription.  Only the smallest eigenpair is computed
   (``eigh(..., subset_by_index=[0, 0])``).
3. Downstream quantities in test3.m that involve the M x p matrix of
   pseudoeigenfunctions and the M x M matrix G (normalization
   ``pefun' * G * pefun``, the Gram matrix ``Psi = pefuns' * G * pefuns``,
   ``G_KRR * pefuns`` and ``h' * pefuns``) are computed in the r-dimensional
   reduced coordinates, e.g. Psi = V^H W_G V with W_G = S^{-1/2} U^T G U S^{-1/2}
   (an r x r matrix computed once).  These are algebraically identical to the
   Matlab expressions.
"""

from __future__ import annotations

import os
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from .kernels import wendland_matrix


def kernel_matrices(x_data: np.ndarray, x_prev: np.ndarray, width: float):
    """Kernel matrices (G, A, R) for the backward dynamics with the Wendland kernel.

    Equivalent to ``[G, A, R] = generate_matrices_kernelized(x_data', x_prev', kernel_x)``
    followed by ``G = (G+G')/2; R = (R+R')/2`` in test3.m.
    """
    G = wendland_matrix(x_data, x_data, width)
    A = wendland_matrix(x_data, x_prev, width)
    R = wendland_matrix(x_prev, x_prev, width)
    G = 0.5 * (G + G.T)
    R = 0.5 * (R + R.T)
    return G, A, R


def _smallest_eigpair(T: np.ndarray):
    w, v = eigh(T, subset_by_index=[0, 0], check_finite=False, driver="evr")
    return w[0], v[:, 0]


class ReducedResDMD:
    """Rank-r reduced kernel ResDMD (computed once, reused for all lambdas)."""

    def __init__(self, G: np.ndarray, A: np.ndarray, R: np.ndarray, r: int,
                 verbose: bool = True):
        M = G.shape[0]
        r = min(int(r), M)
        t0 = time.perf_counter()
        # top-r eigenpairs of the symmetric PSD matrix G (= eigs(G, r, 'largestabs'))
        sig, U = eigh(G, subset_by_index=[M - r, M - 1], check_finite=False)
        sig, U = sig[::-1], U[:, ::-1]  # descending, as eigs
        if np.any(sig <= 0):
            raise ValueError("G has non-positive eigenvalues among the top r; reduce r.")
        self.sig = sig
        self.U = U
        self.US = U / np.sqrt(sig)[None, :]  # U S^{-1/2}  (M x r)
        self.A2 = self.US.T @ A @ self.US
        R2 = self.US.T @ R @ self.US
        self.R2 = 0.5 * (R2 + R2.T)
        WG = self.US.T @ G @ self.US  # = I up to rounding
        self.WG = 0.5 * (WG + WG.T)
        self.r = r
        if verbose:
            print(f"  rank-{r} reduction of {M}x{M} kernel matrices: "
                  f"{time.perf_counter() - t0:.1f} s")

    def pencil(self, lam: complex) -> np.ndarray:
        """T(lambda) = R2 - lambda A2^T - conj(lambda) A2 + |lambda|^2 I."""
        return (self.R2 - lam * self.A2.T - np.conj(lam) * self.A2
                + (abs(lam) ** 2) * np.eye(self.r))

    def _solve_chunk(self, lams):
        out_res = np.empty(len(lams))
        out_v = np.empty((self.r, len(lams)), dtype=complex)
        for j, lam in enumerate(lams):
            w, v = _smallest_eigpair(self.pencil(lam))
            out_res[j] = np.sqrt(max(w.real, 0.0))
            out_v[:, j] = v
        return out_res, out_v

    def pseudoeigenfunctions(self, lams, n_jobs: int | None = None,
                             normalize: bool = True, verbose: bool = True):
        """Residuals and reduced coefficient vectors for all candidate eigenvalues.

        Parameters
        ----------
        lams : array of complex candidate eigenvalues (length p).
        n_jobs : number of parallel threads (default: all cores).
        normalize : rescale each function to unit RKHS norm, as in test3.m
            (``pefuns(:,i) / sqrt(real(pefuns(:,i)'*G*pefuns(:,i)))``).

        Returns
        -------
        res : (p,) residuals.
        V : (r, p) complex reduced coefficients; the full coefficient vectors
            (``pefuns`` in Matlab) are ``self.full(V) = U S^{-1/2} V``.
        """
        lams = np.asarray(lams, dtype=complex).ravel()
        n_jobs = n_jobs or os.cpu_count() or 1
        n_chunks = max(1, min(len(lams), 4 * n_jobs))
        chunks = np.array_split(np.arange(len(lams)), n_chunks)
        t0 = time.perf_counter()
        with threadpool_limits(limits=1):
            out = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(self._solve_chunk)(lams[idx]) for idx in chunks
            )
        res = np.concatenate([o[0] for o in out])
        V = np.concatenate([o[1] for o in out], axis=1)
        if normalize:
            nrm2 = np.real(np.einsum("ip,ij,jp->p", V.conj(), self.WG, V))
            V = V / np.sqrt(nrm2)[None, :]
        if verbose:
            print(f"  {len(lams)} pseudoeigenfunctions (r = {self.r}, {n_jobs} threads): "
                  f"{time.perf_counter() - t0:.1f} s")
        return res, V

    # ---- conversions to full coefficient space ---------------------------
    def full(self, V: np.ndarray) -> np.ndarray:
        """Full coefficient vectors U S^{-1/2} V (M x p), i.e. Matlab's ``pefuns``."""
        return self.US @ V

    def gram(self, V: np.ndarray) -> np.ndarray:
        """Psi = pefuns^H G pefuns, computed in reduced coordinates (p x p)."""
        return V.conj().T @ self.WG @ V

    def rows_times_pefuns(self, B: np.ndarray, V: np.ndarray) -> np.ndarray:
        """B @ pefuns for any (n x M) matrix B (e.g. rows of G, or h_data^T)."""
        return (B @ self.US) @ V


# --------------------------------------------------------------------------
# Helpers for Algorithm 3 (moved here from test3.py so notebooks can import them)
# --------------------------------------------------------------------------
def candidate_eigenvalues(p: int, arc: float = np.pi / 2) -> np.ndarray:
    """Mid-points of p equal intervals of the arc (-arc, arc) on the unit circle.

    test3.m uses arc = pi/2, i.e. |arg(lambda)| < pi/2.
    """
    angles = np.linspace(-arc, arc, p + 1)
    angles = angles[:-1] + (angles[1] - angles[0]) / 2
    return np.exp(1j * angles)


def koopman_observer_data(red: ReducedResDMD, G: np.ndarray, x_data: np.ndarray,
                          lam: np.ndarray, res: np.ndarray, V: np.ndarray,
                          m: int = 3, beta: float = 0.9, ell: int = 50,
                          res_threshold: float | None = None, stride: int = 5,
                          psi_reg: float = 1e-4, h_index: int = 1):
    """KRR training data (x_KRR, z_KRR) of Algorithm 3 (steps 2b-3 of test3.m).

    Keeps the pseudoeigenfunctions with residual <= res_threshold (default:
    max(res), i.e. all), projects the kernel sections at every ``stride``-th
    snapshot onto them (Tikhonov ``psi_reg`` on the Gram matrix Psi), and
    evaluates the truncated zeta through the eigenvalues.  All products with
    the M x p matrix of pseudoeigenfunctions are done in reduced coordinates.

    Returns x_KRR, z_KRR, and the number p_cut of functions kept.
    """
    from .kkl import zeta_from_eigenvalues

    if res_threshold is None:
        res_threshold = res.max()
    keep = res <= res_threshold
    V_cut, lam_cut = V[:, keep], lam[keep]
    p_cut = V_cut.shape[1]
    h_on_pefuns = red.rows_times_pefuns(x_data[:, h_index][None, :], V_cut)[0]
    pick = np.arange(0, x_data.shape[0], stride)
    Psi = red.gram(V_cut)
    GKP = red.rows_times_pefuns(G[pick, :], V_cut)
    c_x = np.linalg.solve(Psi + psi_reg * np.eye(p_cut), GKP.conj().T)
    w = zeta_from_eigenvalues(lam_cut, m, beta, ell) * h_on_pefuns[None, :]
    z_KRR = np.real((w @ c_x).T)
    return x_data[pick], z_KRR, p_cut
