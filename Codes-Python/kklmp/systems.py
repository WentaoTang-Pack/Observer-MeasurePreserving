"""Dynamical systems used in the numerical examples.

Translation of ``Lorenz_forward.m``, ``Lorenz_simulate.m`` and the ``forward``
subfunction of ``rotation.m``.

Efficiency notes (relative to the Matlab code)
----------------------------------------------
* ``Lorenz_simulate.m`` calls ``ode45`` once per sampling step.  Here a whole
  orbit is integrated by ONE call to ``solve_ivp`` with ``t_eval`` on the
  sampling grid, which is both faster and more accurate.
* Many orbits (e.g. 1000 initial conditions in test1, 250 in test3) are
  integrated simultaneously as one stacked ODE with a vectorized right-hand
  side, so the Python overhead is paid once rather than per trajectory.
* The default tolerances (``rtol=1e-9, atol=1e-9``, DOP853) are much tighter
  than Matlab's ``ode45`` defaults (``RelTol=1e-3, AbsTol=1e-6``).  Since the
  Lorenz system is chaotic, individual trajectories will therefore NOT
  coincide with the Matlab ones beyond a few time units; statistics on the
  attractor are unaffected.  Pass ``rtol=1e-3, atol=1e-6, method="RK45"`` to
  mimic ``ode45`` more closely.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# Lorenz parameters (as in the Matlab code)
SIGMA, RHO, BETA_L = 10.0, 28.0, 8.0 / 3.0


def lorenz_rhs(x: np.ndarray) -> np.ndarray:
    """Lorenz vector field, vectorized: ``x`` has shape (..., 3)."""
    x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
    return np.stack(
        (SIGMA * (x2 - x1), x1 * (RHO - x3) - x2, x1 * x2 - BETA_L * x3), axis=-1
    )


def simulate_lorenz(
    x0: np.ndarray,
    dt: float = 0.01,
    T: float = 1.0,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    method: str = "DOP853",
) -> np.ndarray:
    """Sampled Lorenz orbit(s) on the grid ``0:dt:T`` (cf. ``Lorenz_simulate.m``).

    Parameters
    ----------
    x0 : array of shape (3,) or (N, 3)
        Initial condition(s).
    dt, T : float
        Sampling time and horizon; the grid has ``round(T/dt) + 1`` points.

    Returns
    -------
    orbit : array of shape (n_steps + 1, 3) for a single initial condition,
        or (N, n_steps + 1, 3) for N initial conditions.
    """
    x0 = np.asarray(x0, dtype=float)
    single = x0.ndim == 1
    X0 = np.atleast_2d(x0)
    N = X0.shape[0]
    n_steps = int(round(T / dt))
    t_eval = dt * np.arange(n_steps + 1)

    def f(_t, y):
        return lorenz_rhs(y.reshape(N, 3)).ravel()

    sol = solve_ivp(f, (0.0, t_eval[-1]), X0.ravel(), t_eval=t_eval,
                    method=method, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    orbits = sol.y.reshape(N, 3, -1).transpose(0, 2, 1)  # (N, n_steps+1, 3)
    return orbits[0] if single else orbits


def lorenz_forward(x: np.ndarray, dt: float = 0.01, rtol: float = 1e-9,
                   atol: float = 1e-9, method: str = "DOP853") -> np.ndarray:
    """One sampling step of the Lorenz flow, x -> f(x) (cf. ``Lorenz_forward.m``).

    Accepts a single state (3,) or a batch (N, 3).
    """
    x = np.asarray(x, dtype=float)
    out = simulate_lorenz(x, dt=dt, T=dt, rtol=rtol, atol=atol, method=method)
    return out[-1] if x.ndim == 1 else out[:, -1]


def lorenz_backward(x: np.ndarray, dt: float = 0.01, rtol: float = 1e-10,
                    atol: float = 1e-10) -> np.ndarray:
    """One step of the inverse map, x -> f^{-1}(x) (backward integration)."""
    X = np.atleast_2d(np.asarray(x, dtype=float))
    N = X.shape[0]
    sol = solve_ivp(lambda _t, y: -lorenz_rhs(y.reshape(N, 3)).ravel(),
                    (0.0, dt), X.ravel(), t_eval=[dt], method="DOP853",
                    rtol=rtol, atol=atol)
    out = sol.y[:, -1].reshape(N, 3)
    return out[0] if np.ndim(x) == 1 else out


def sample_snapshots(rng: np.random.Generator, no_traj: int = 250, no_steps: int = 20,
                     dt: float = 0.01, burn_in: float = 3.0):
    """Snapshot pairs of test3.m: uniform initial conditions on [-25,25]^2 x [0,50],
    ``burn_in`` time units of transient, then ``no_steps`` steps per trajectory.

    Returns (x_prev, x_data) with x_data = f(x_prev), each of shape (no_traj*no_steps, 3).
    """
    x0 = 50 * (rng.random((no_traj, 3)) - 0.5)
    x0[:, 2] += 25
    orbits = simulate_lorenz(x0, dt, burn_in + no_steps * dt)[:, -(no_steps + 1):, :]
    return orbits[:, :-1, :].reshape(-1, 3), orbits[:, 1:, :].reshape(-1, 3)


# --------------------------------------------------------------------------
# Planar system with a stable limit cycle (rotation.m)
# --------------------------------------------------------------------------
def rotation_rhs(x: np.ndarray, a: float = 0.2, c: float = 0.25) -> np.ndarray:
    """Continuous-time vector field of the ``forward`` subfunction in rotation.m."""
    s = 1.0 + a - a * (x[..., 0] ** 2 + x[..., 1] ** 2)
    return np.stack((s * x[..., 0] - c * x[..., 1], s * x[..., 1] + c * x[..., 0]), axis=-1)


def rotation_forward(x: np.ndarray, a: float = 0.2, c: float = 0.25,
                     rtol: float = 1e-10, atol: float = 1e-10) -> np.ndarray:
    """Time-1 map of the rotation example (``ode45`` over ``0:0.05:1`` in Matlab)."""
    sol = solve_ivp(lambda _t, y: rotation_rhs(y, a, c), (0.0, 1.0),
                    np.asarray(x, float), method="DOP853", rtol=rtol, atol=atol)
    return sol.y[:, -1]


# --------------------------------------------------------------------------
# Jacobians of the backward output map along recorded orbits (R1, Assumption 4 check)
# --------------------------------------------------------------------------
def _lorenz_jac_batch(x: np.ndarray) -> np.ndarray:
    N = x.shape[0]
    J = np.zeros((N, 3, 3))
    J[:, 0, 0], J[:, 0, 1] = -SIGMA, SIGMA
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = RHO - x[:, 2], -1.0, -x[:, 0]
    J[:, 2, 0], J[:, 2, 1], J[:, 2, 2] = x[:, 1], x[:, 0], -BETA_L
    return J


def _step_jacobian(x: np.ndarray, dt: float) -> np.ndarray:
    """Jacobian of one RK4 step of length dt at the points x (N, 3) -> (N, 3, 3)."""
    I = np.eye(3)[None]
    k1 = lorenz_rhs(x); K1 = _lorenz_jac_batch(x)
    x2 = x + 0.5 * dt * k1; k2 = lorenz_rhs(x2); K2 = _lorenz_jac_batch(x2) @ (I + 0.5 * dt * K1)
    x3 = x + 0.5 * dt * k2; k3 = lorenz_rhs(x3); K3 = _lorenz_jac_batch(x3) @ (I + 0.5 * dt * K2)
    x4 = x + dt * k3; K4 = _lorenz_jac_batch(x4) @ (I + dt * K3)
    return I + dt / 6.0 * (K1 + 2 * K2 + 2 * K3 + K4)


def backward_jacobians(orbits: np.ndarray, n_steps: int, dt: float = 0.01) -> np.ndarray:
    """D(f^{-s})(x_0) for s = 1..n_steps along recorded forward orbits.

    ``orbits`` has shape (N, >= n_steps + 1, 3) with orbits[:, -1] = x_0 and orbits[:, -1-s] = f^{-s}(x_0).
    The Jacobian of f^{-s} at x_0 is the inverse of the forward Jacobian from f^{-s}(x_0) to x_0, which is
    accumulated step by step from the one-step Jacobians (forward variational equation, RK4) and inverted
    one step at a time; this avoids integrating the (strongly expanding) backward flow.
    Returns B of shape (N, n_steps, 3, 3).
    """
    N = orbits.shape[0]
    B = np.empty((N, n_steps, 3, 3))
    cur = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
    for s in range(1, n_steps + 1):
        M = _step_jacobian(orbits[:, -1 - s, :], dt)      # D f at f^{-s}(x_0)
        cur = np.linalg.solve(M, cur)                       # D f^{-s} = (D f)^{-1} D f^{-(s-1)}
        B[:, s - 1] = cur
    return B
