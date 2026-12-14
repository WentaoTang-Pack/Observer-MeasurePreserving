"""Shared helpers for the driver scripts (paths, saving, plotting style)."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; remove to show windows interactively
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

plt.rcParams.update({
    "font.size": 10,
    "mathtext.fontset": "stix",
    "font.family": "STIXGeneral",
    "axes.grid": False,
})


def ensure_dirs():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)


def savefig(fig, name: str):
    """Save a figure as PDF (vector) in figures/ ."""
    ensure_dirs()
    path = FIGURES / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path.relative_to(HERE)}")


def savemat(name: str, **arrays):
    """Save results as a Matlab-compatible .mat file in results/ (same variable names)."""
    ensure_dirs()
    path = RESULTS / f"{name}.mat"
    sio.savemat(path, {k: np.asarray(v) for k, v in arrays.items()})
    print(f"  results -> {path.relative_to(HERE)}")
    return path


def loadmat(path) -> dict:
    """Load a .mat file and squeeze 1x1 arrays to scalars."""
    d = sio.loadmat(path)
    out = {}
    for k, v in d.items():
        if k.startswith("__"):
            continue
        out[k] = v.item() if v.size == 1 else v
    return out


def n_jobs_default():
    return os.cpu_count() or 1
