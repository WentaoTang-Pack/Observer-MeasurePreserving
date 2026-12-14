"""Comparison observers and evaluation tools for the Lorenz example (added in the R1 revision).

* ``rk4_step`` / ``rk4_step_jac``: one sampling step of the Lorenz flow by a
  classical Runge--Kutta step (the model used by the model-based observers),
  with the exact Jacobian of that discrete map.
* ``ekf``: discrete-time extended Kalman filter with the exact Jacobian of the
  RK4 map (the earlier ``L_lin.m`` used a wrong third Jacobian row).
* ``ukf``: unscented Kalman filter (Wan & van der Merwe scaled sigma points).
* ``lipschitz_observer``: the Luenberger observer with the Lipschitz-based gain
  of the submitted manuscript (Rajamani-type design, gain from ``raghavan_gain``).
* ``NeuralKKL``: a "neural KKL" observer, i.e. the same filter (A_beta, b_beta)
  with zeta^dagger learned by a multilayer perceptron instead of KRR
  (cf. Ramos et al. 2020; Niazi et al. 2023; Peralez & Nadri 2021).

All observers return the *one-step predicted* estimate x_hat_t, which uses
y_0, ..., y_{t-1} only, i.e. the same information as the KKL estimate
x_hat_t = zeta^dagger(z_t) with z_{t+1} = A z_t + b y_t.
"""

from __future__ import annotations

import numpy as np

from .systems import lorenz_rhs, SIGMA, RHO, BETA_L

C_OUT = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# model: RK4 map and its Jacobian
# ---------------------------------------------------------------------------
TRUE_PARAMS = (SIGMA, RHO, BETA_L)


def model_rhs(x: np.ndarray, params=TRUE_PARAMS) -> np.ndarray:
    """Lorenz vector field with parameters (sigma, rho, beta) used by the model-based observers."""
    s, r, b = params
    x1, x2, x3 = x[..., 0], x[..., 1], x[..., 2]
    return np.stack((s * (x2 - x1), x1 * (r - x3) - x2, x1 * x2 - b * x3), axis=-1)


def lorenz_jac(x: np.ndarray, params=TRUE_PARAMS) -> np.ndarray:
    """Exact Jacobian of the Lorenz vector field at x (shape (3,))."""
    s, r, b = params
    return np.array([[-s, s, 0.0],
                     [r - x[2], -1.0, -x[0]],
                     [x[1], x[0], -b]])


def rk4_step(x: np.ndarray, dt: float, params=TRUE_PARAMS) -> np.ndarray:
    """One RK4 step; x may be (3,) or (N, 3)."""
    f = lambda v: model_rhs(v, params)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_step_jac(x: np.ndarray, dt: float, params=TRUE_PARAMS):
    """RK4 step and the exact Jacobian of the RK4 map at x (x of shape (3,))."""
    I = np.eye(3)
    f = lambda v: model_rhs(v, params)
    J = lambda v: lorenz_jac(v, params)
    k1 = f(x); K1 = J(x)
    x2 = x + 0.5 * dt * k1; k2 = f(x2); K2 = J(x2) @ (I + 0.5 * dt * K1)
    x3 = x + 0.5 * dt * k2; k3 = f(x3); K3 = J(x3) @ (I + 0.5 * dt * K2)
    x4 = x + dt * k3; k4 = f(x4); K4 = J(x4) @ (I + dt * K3)
    xn = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    Fx = I + dt / 6.0 * (K1 + 2 * K2 + 2 * K3 + K4)
    return xn, Fx


# ---------------------------------------------------------------------------
# model-based observers
# ---------------------------------------------------------------------------
def ekf(y: np.ndarray, dt: float, q: float, r: float, x0: np.ndarray, p0: float = 100.0,
        params=TRUE_PARAMS):
    """Extended Kalman filter; returns predicted estimates x_hat_0..x_hat_T (T = len(y)).

    Process noise covariance Q = q I per step, measurement noise variance r.
    """
    T = len(y)
    xs = np.empty((T + 1, 3))
    x = np.asarray(x0, float).copy(); P = p0 * np.eye(3); Q = q * np.eye(3)
    xs[0] = x
    for t in range(T):
        # measurement update with y_t
        S = P[1, 1] + r
        K = P[:, 1] / S
        x = x + K * (y[t] - x[1])
        P = P - np.outer(K, P[1, :])
        # prediction to t+1
        x, F = rk4_step_jac(x, dt, params)
        P = F @ P @ F.T + Q
        P = 0.5 * (P + P.T)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e6:
            xs[t + 1:] = np.nan
            return xs
        xs[t + 1] = x
    return xs


def ukf(y: np.ndarray, dt: float, q: float, r: float, x0: np.ndarray, p0: float = 100.0,
        alpha: float = 1.0, beta_ut: float = 2.0, kappa: float = 0.0, params=TRUE_PARAMS):
    """Unscented Kalman filter (scaled sigma points); returns predicted estimates."""
    n = 3
    lam = alpha**2 * (n + kappa) - n
    Wm = np.full(2 * n + 1, 1.0 / (2 * (n + lam))); Wm[0] = lam / (n + lam)
    Wc = Wm.copy(); Wc[0] += 1 - alpha**2 + beta_ut
    T = len(y)
    xs = np.empty((T + 1, 3))
    x = np.asarray(x0, float).copy(); P = p0 * np.eye(3); Q = q * np.eye(3)
    xs[0] = x
    for t in range(T):
        # measurement update with y_t (linear output: exact Kalman update)
        S = P[1, 1] + r
        K = P[:, 1] / S
        x = x + K * (y[t] - x[1])
        P = P - np.outer(K, P[1, :])
        # unscented prediction
        try:
            Ls = np.linalg.cholesky((n + lam) * (0.5 * (P + P.T)) + 1e-12 * np.eye(3))
        except np.linalg.LinAlgError:
            xs[t + 1:] = np.nan
            return xs
        X = np.vstack([x, x + Ls.T, x - Ls.T])
        Xn = rk4_step(X, dt, params)
        x = Wm @ Xn
        D = Xn - x
        P = (Wc[:, None] * D).T @ D + Q
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e6:
            xs[t + 1:] = np.nan
            return xs
        xs[t + 1] = x
    return xs


def lipschitz_observer(y: np.ndarray, dt: float, L: np.ndarray, x0=None, params=TRUE_PARAMS):
    """Luenberger observer with a Lipschitz-based gain (forward-Euler copy of the model)."""
    T = len(y)
    xs = np.zeros((T + 1, 3))
    if x0 is not None:
        xs[0] = x0
    for k in range(T):
        xe = xs[k]
        xs[k + 1] = xe + dt * model_rhs(xe, params) + L * (y[k] - C_OUT @ xe)
        if not np.all(np.isfinite(xs[k + 1])) or np.abs(xs[k + 1]).max() > 1e6:
            xs[k + 1:] = np.nan
            break
    return xs


# ---------------------------------------------------------------------------
# neural KKL: zeta^dagger by a multilayer perceptron
# ---------------------------------------------------------------------------
class NeuralKKL:
    """zeta^dagger learned by an MLP (scikit-learn) on standardized (z, x) pairs."""

    def __init__(self, hidden=(64, 64), activation="tanh", alpha=1e-6, max_iter=5000,
                 seed=0, learning_rate_init=1e-3):
        from sklearn.neural_network import MLPRegressor
        self.mlp = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, alpha=alpha,
                                solver="adam", learning_rate_init=learning_rate_init,
                                max_iter=max_iter, early_stopping=True, validation_fraction=0.15,
                                n_iter_no_change=200, tol=1e-9, random_state=seed)

    def fit(self, z, x):
        self.zm, self.zs = z.mean(0), z.std(0)
        self.xm, self.xs = x.mean(0), x.std(0)
        self.mlp.fit((z - self.zm) / self.zs, (x - self.xm) / self.xs)
        return self

    def __call__(self, z):
        z = np.atleast_2d(z)
        return self.mlp.predict((z - self.zm) / self.zs) * self.xs + self.xm


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------
def mse_after(x_est: np.ndarray, x_true: np.ndarray, t0_index: int) -> float:
    """sum_t ||x_hat_t - x_t||^2 / N_t over t >= t0 (nan if the estimate diverged)."""
    d = x_est[t0_index:] - x_true[t0_index:]
    if not np.all(np.isfinite(d)):
        return np.nan
    return float(np.sum(d**2) / d.shape[0])


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator, ref_power: float | None = None):
    """White Gaussian noise at a given SNR (power ratio, in dB) relative to the variance of y."""
    if snr_db is None or np.isinf(snr_db):
        return y.copy(), 0.0
    p = np.var(y) if ref_power is None else ref_power
    sigma = np.sqrt(p / 10 ** (snr_db / 10))
    return y + sigma * rng.standard_normal(y.shape), sigma
