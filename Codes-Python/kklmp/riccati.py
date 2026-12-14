"""Riccati equations for the model-based comparison observers.

* ``care_general`` replaces Matlab's
  ``icare(A, B, Q, R, S, E, G)`` with E = I, i.e. solves

      A^T X + X A - (X B + S) R^{-1} (B^T X + S^T) + X G X + Q = 0

  for the stabilizing solution via the Hamiltonian matrix and an ordered real
  Schur form.  SciPy's ``solve_continuous_are`` does not accept the extra
  quadratic term X G X needed by the comparison.m observer.
* ``ekf_gain_lin`` translates ``L_lin.m`` (a DARE-based gain for the Lorenz
  system linearized at x; not used in comparison.m but kept for completeness).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, schur, solve_discrete_are


def care_general(A, B, Q, R, S=None, G=None) -> np.ndarray:
    A = np.atleast_2d(np.asarray(A, float))
    n = A.shape[0]
    B = np.asarray(B, float).reshape(n, -1)
    R = np.atleast_2d(np.asarray(R, float))
    Q = np.atleast_2d(np.asarray(Q, float))
    S = np.zeros_like(B) if S is None else np.asarray(S, float).reshape(n, -1)
    G = np.zeros((n, n)) if G is None else np.atleast_2d(np.asarray(G, float))
    Rinv = np.linalg.inv(R)
    # eliminate the cross term: A_t = A - B R^{-1} S^T,  Q_t = Q - S R^{-1} S^T
    At = A - B @ Rinv @ S.T
    Qt = Q - S @ Rinv @ S.T
    H = np.block([[At, -B @ Rinv @ B.T + G], [-Qt, -At.T]])
    T, Z, sdim = schur(H, output="real", sort="lhp")
    if sdim != n:
        raise np.linalg.LinAlgError("Hamiltonian has eigenvalues on the imaginary axis.")
    U11, U21 = Z[:n, :n], Z[n:, :n]
    X = np.linalg.solve(U11.T, U21.T).T
    X = 0.5 * (X + X.T)
    resid = A.T @ X + X @ A - (X @ B + S) @ Rinv @ (B.T @ X + S.T) + X @ G @ X + Q
    if np.linalg.norm(resid) > 1e-6 * max(1.0, np.linalg.norm(X)):
        raise np.linalg.LinAlgError(f"CARE residual too large: {np.linalg.norm(resid):.2e}")
    return X


def lorenz_jacobian(x):
    """Jacobian matrix of the Lorenz vector field as written in L_lin.m.

    NOTE: L_lin.m uses the (3,1) entry ``x(2) - 8/3`` and (3,3) entry 0, whereas
    the exact Jacobian has (3,1) = x2 and (3,3) = -8/3.  The Matlab expression is
    reproduced here unchanged (L_lin.m is not used in the reported results).
    """
    return np.array([[-10.0, 10.0, 0.0],
                     [28.0 - x[2], -1.0, -x[0]],
                     [x[1] - 8.0 / 3.0, x[0], 0.0]])


def ekf_gain_lin(x, dt: float = 0.01) -> np.ndarray:
    """Translation of L_lin.m (DARE-based linear observer gain at x)."""
    C = np.array([[0.0, 1.0, 0.0]])

    def gain(xx):
        A_lin = expm(dt * lorenz_jacobian(xx))
        P = solve_discrete_are(A_lin.T, C.T, np.eye(3), np.eye(1))
        return P @ C.T

    try:
        return gain(np.asarray(x, float))
    except (np.linalg.LinAlgError, ValueError):
        return gain(15.0 * np.ones(3))


def raghavan_gain(dt: float = 0.01, gamma: float = 1.0, ep: float = 1e-4) -> np.ndarray:
    """Gain of the model-based (Lipschitz/Raghavan-type) Luenberger observer in comparison.m.

    Matlab: [P,~,~] = icare(A_rag', C', (1+ep)*eye(3), ep, zeros(3,1), eye(3), gamma^2*eye(3));
            L_rag = P*C'/(2*ep)*dt,
    where gamma is the assumed Lipschitz constant of the nonlinear terms.
    """
    A_rag = np.array([[-10.0, 10.0, 0.0], [28.0, -1.0, 0.0], [0.0, 0.0, -8.0 / 3.0]])
    C = np.array([[0.0, 1.0, 0.0]])
    P = care_general(A_rag.T, C.T, (1 + ep) * np.eye(3), np.array([[ep]]),
                     S=np.zeros((3, 1)), G=gamma**2 * np.eye(3))
    return (P @ C.T / (2 * ep) * dt).ravel()
