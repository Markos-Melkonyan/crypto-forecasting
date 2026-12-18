"""Единое оформление графиков проекта."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, SURFACE, GRID = "#23231f", "#6b6a63", "#fcfcfb", "#e7e6e1"
ASSET_COLORS = {"BTC": BLUE, "ETH": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("diverging", [BLUE, "#f0efec", "#e34948"])


def apply_style() -> None:
    """Применяет оформление ко всем последующим графикам matplotlib."""
    plt.rcParams.update({
        "figure.dpi": 110, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 1.3, "font.size": 9.5,
    })
