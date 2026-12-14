"""Figure style for the manuscript figures (plain matplotlib, no extra dependencies).

Sizes are set for the printed size in the CACE (Elsevier cas-sc) layout: a full
text width of 6.5 in. Figures are drawn at their final width, so the smallest
text (tick labels) is 7 pt in print; titles/axis labels 9 pt, legends 8 pt.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

TEXT_WIDTH = 6.5          # in, \textwidth of the manuscript (468 pt)

# one colour per observer, used in every figure (Okabe-Ito, colour-blind safe)
COLORS = {
    "Truth": "0.70",
    "Alg. 1": "#0072B2",
    "Alg. 2": "#D55E00",
    "Alg. 3": "#009E73",
    "Neural KKL": "#CC79A7",
    "Lipschitz": "#000000",
    "EKF": "#E69F00",
    "UKF": "#56B4E9",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left",
        "lines.linewidth": 1.0, "savefig.dpi": 400, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 100,
    })
