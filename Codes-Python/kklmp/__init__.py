"""kklmp -- data-driven KKL observers for measure-preserving systems.

Python translation of the Matlab codes in ``Codes/`` (Tang, "Data-Driven State
Observers for Measure-Preserving Systems").  Modules:

systems   Lorenz system and the planar rotation example (simulation).
kernels   Wendland / Gaussian kernel matrices, kernel ridge regression (KRR),
          cross-validation.
kkl       Deep KKL observer: filter matrices, coefficient table, evaluation of
          the truncated zeta map from output histories.
resdmd    Kernelized ResDMD: kernel matrices (G, A, R), rank-r reduction and
          (parallel) computation of pseudoeigenfunctions.
riccati   Riccati solvers used by the model-based comparison observers.
"""

from . import systems, kernels, kkl, resdmd, riccati  # noqa: F401

__all__ = ["systems", "kernels", "kkl", "resdmd", "riccati"]
