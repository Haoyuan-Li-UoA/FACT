"""Shared style constants for all AAAI-27 AISI submission figures.

Only DejaVu Serif is available on this machine (no Times/STIX installed system-wide);
DejaVu Serif is bundled with matplotlib itself and renders as a genuine serif face,
so it is used as the closest available stand-in for Times New Roman / STIX.
"""
from __future__ import annotations

import matplotlib as mpl

# ---- Okabe-Ito colorblind-safe palette ----
BLACK = "#000000"
ORANGE = "#E69F00"
SKY_BLUE = "#56B4E9"
BLUISH_GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
REDDISH_PURPLE = "#CC79A7"
GRAY = "#7F7F7F"
LIGHT_GRAY = "#BBBBBB"

COLOR_OURS = BLUE            # primary "Ours / Fusion" color everywhere
COLOR_BASELINE_1 = GRAY
COLOR_BASELINE_2 = "#4D4D4D"
COLOR_RANDOM = "#999999"

# task colors for Fig 2 (modality ladder): one hue per task
TASK_COLORS = {
    "T1": BLUE,
    "T2": VERMILLION,
    "T3": BLUISH_GREEN,
}

# figure sizes (inches), AAAI double-column layout
SINGLE_COL = (3.3, 2.6)
SINGLE_COL_TALL = (3.3, 3.2)
DOUBLE_COL = (7.0, 2.8)
DOUBLE_COL_TALL = (7.0, 3.5)


def apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def savefig(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight")
    print(f"saved -> {path}")
