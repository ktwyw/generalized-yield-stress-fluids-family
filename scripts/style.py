"""Shared figure style for the five-parameter yield-stress paper.

House style: drawn at the manuscript text width (elsarticle preprint,
12 pt: 390 pt) and included at 100%; serif type, 8.5 pt axis labels and
7.5 pt ticks; 1.5 pt data lines; boxed axes with inward ticks on all four
sides.  Colours: the Okabe-Ito colour-blind-safe set for curves (as in
ktwyw/publication-figures) and seaborn's sequential maps (mako, rocket) for
heatmaps.  Every figure script reads archived data from results/ only.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TEXTWIDTH_IN = 390.0 / 72.27

# Okabe-Ito
BLUE, VERMILLION, GREEN, PINK = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
ORANGE, SKY, YELLOW, BLACK = "#E69F00", "#56B4E9", "#F0E442", "#000000"
GREY = "#767676"

# One colour and line style per member of the family, used in every figure
MODEL_STYLE = {
    "5P":  dict(color=BLACK, ls="-", label="5P"),
    "GB":  dict(color=VERMILLION, ls="-", label="generalized Bingham (GB)"),
    "GC":  dict(color=BLUE, ls="-", label="generalized Casson (GC)"),
    "T0":  dict(color=GREEN, ls="--", label=r"$\tau_0 = 0$ (T0)"),
    "CY":  dict(color=GREEN, ls="-.", label=r"CY, $\eta_\infty = 0$ (T0, $m<0$)"),
    "HB":  dict(color=ORANGE, ls="--", label="Herschel–Bulkley (HB)"),
    "HC":  dict(color=PINK, ls="--", label="Heinz–Casson (HC)"),
    "MB":  dict(color=GREY, ls=":", label="modified Bingham (MB)"),
    "CTS": dict(color=SKY, ls="-.", label="Caggioni et al. (CTS)"),
}
MODEL_ORDER = ["5P", "GC", "GB", "T0", "HC", "HB", "MB", "CTS"]

# The three terms of tau^m (Fig. 2c, d): colours outside the member palette
TERM_STYLE = {
    "yield":   dict(color="#4D4D4D", label=r"yield term $\tau_0^m$"),
    "plastic": dict(color="#7570B3", label=r"plastic term $(\mu_p\dot\gamma)^m$"),
    "power":   dict(color="#A6761D", label=r"power-law term $K\dot\gamma^n$"),
}


def light_cmap(name, lo=0.0, hi=0.72):
    """Sequential map cut before its darkest end: printer-friendly, no black
    regions, luminance still monotone so that the map reads in greyscale."""
    import numpy as np
    base = plt.get_cmap(name)
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_light", base(np.linspace(lo, hi, 256)))


def use_style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": 0.9, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "lines.markeredgewidth": 0.9, "patch.linewidth": 0.8,
        "axes.spines.top": True, "axes.spines.right": True,
        "xtick.top": True, "ytick.right": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "axes.grid": False, "legend.frameon": False,
        "legend.handlelength": 2.2, "legend.labelspacing": 0.3,
        "savefig.bbox": "standard", "savefig.dpi": 400,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def panel_label(ax, letter, dx=-0.13, dy=1.02):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=8.5)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    w, h = fig.get_size_inches()
    print(f"figures/{name}.pdf  ({w * 72.27:.0f} pt x {h * 72.27:.0f} pt)")
