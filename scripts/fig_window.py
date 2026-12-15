#!/usr/bin/env python3
"""Figs. 6 and 7: model selection and yield stress over window width and noise.

Synthetic data: 8 rates per decade, windows of 3-8 decades centred on the
crossover rates of the true model, 0.5-5% relative Gaussian noise, 20 data
sets per cell; every member fitted start-free, fits on a degenerate edge
left out of the AICc ranking (results/window_study_<truth>_s20.csv).
Three true models: 5P (crossovers near 50 1/s), 5P with separated
crossovers (windows centred at 400 1/s) and GB (control).

Colour maps are light sequential maps cut before their darkest end, so that
no cell is black and the figures print well.

Fig. 6, which model the data support (one colour scale, high is good):
 (a) 5P: true model picked by AICc, (b) 5P: true model within dAICc < 2,
 (c) separated 5P: picked, (d) GB: picked.  Small italic numbers in (a), (c)
 and (d): data sets (of 20) in which the ambiguity flag fires (results/archive).
Fig. 7, the yield stress; the error of a fit is |tau0_fit/tau0 - 1|.
Rows 1-2, median error (one colour scale, low is good):
 (a) 5P: AICc winner, (b) 5P: forced 5P fit, (c) separated 5P and (d) GB:
 AICc winner.
Row 3, share of data sets with error > 50% (a second colour scale):
 (e) 5P: AICc winner, (f) 5P: forced 5P fit.
"""
import csv
import glob
import math
from collections import defaultdict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from style import RESULTS, TEXTWIDTH_IN, light_cmap, save, use_style

CMAP_GOOD = light_cmap("GnBu", 0.02, 0.75)   # share picked: high is good
CMAP_ERR = light_cmap("YlOrRd", 0.0, 0.70)   # median error: low is good
CMAP_FAIL = light_cmap("Purples", 0.03, 0.72)  # share failing: low is good
FAIL = 0.5                                                  # error that counts as losing tau0


def load(truth):
    rows = list(csv.DictReader(open(RESULTS / f"window_study_{truth}_s20.csv")))
    dec = sorted({float(r["decades"]) for r in rows})
    noi = sorted({float(r["noise"]) for r in rows})
    return rows, dec, noi


def grid(rows, dec, noi, fun):
    Z = np.full((len(dec), len(noi)), np.nan)
    for i, D in enumerate(dec):
        for j, s in enumerate(noi):
            cell = [r for r in rows if float(r["decades"]) == D and float(r["noise"]) == s]
            Z[i, j] = fun(cell)
    return Z


def share_picked(cell):
    return np.mean([r["true_picked"] == "True" for r in cell])


def share_close(cell):
    return np.mean([float(r["true_dAICc"]) < 2.0 for r in cell])


def _err(r, key):
    return abs(float(r[key]) / float(r["tau0_true"]) - 1.0)


def tau0_err(key):
    return lambda cell: np.median([_err(r, key) for r in cell])


def tau0_fail(key):
    return lambda cell: np.mean([_err(r, key) > FAIL for r in cell])


def flag_grid(truth, dec, noi):
    """Data sets per cell in which the ambiguity flag fires (results/archive):
    the best fit with every fit ranked is a tau0 = 0 fit on the edge n -> 0,
    while the edge rule selects a member with a positive yield stress."""
    def aicc(r):
        N, kk, S = int(r["N"]), int(r["k"]) + 1, float(r["S"])
        return N * math.log(S / N) + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)

    def edge(r):
        return ("n->0" in r["flags"]) or ("n~m" in r["flags"])

    def tau0(r):
        return float(r["tau0"]) if r["tau0"] not in ("", "nan") else 0.0

    groups = defaultdict(list)
    for f in glob.glob(str(RESULTS / "archive" / f"window_{truth}_*.csv")):
        for r in csv.DictReader(open(f)):
            groups[(float(r["decades"]), float(r["noise"]), r["seed"])].append(r)
    F = np.zeros((len(dec), len(noi)), dtype=int)
    for (D, s, _), fits in groups.items():
        un = min(fits, key=aicc)
        ok = [f for f in fits if not edge(f)] or fits
        scr = min(ok, key=aicc)
        if ("n->0" in un["flags"]) and tau0(un) == 0.0 and tau0(scr) > 0.0:
            F[dec.index(D), noi.index(s)] += 1
    return F


def heat(ax, Z, dec, noi, cmap, label, letter, xlabel, ylabel, flags=None):
    im = ax.imshow(np.clip(Z, 0, 1), origin="lower", cmap=cmap, vmin=0, vmax=1,
                   aspect="auto", interpolation="nearest")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            rgba = cmap(min(max(Z[i, j], 0), 1))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, f"{100 * Z[i, j]:.0f}", ha="center", va="center",
                    fontsize=7.5, color="black" if lum > 0.5 else "white")
            if flags is not None and flags[i, j] > 0:
                ax.text(j + 0.45, i - 0.44, f"{flags[i, j]}", ha="right", va="bottom",
                        fontsize=5.5, color="0.15" if lum > 0.5 else "white", style="italic")
    ax.set_xticks(range(len(noi)))
    ax.set_xticklabels([f"{100 * s:g}" for s in noi])
    ax.set_yticks(range(len(dec)))
    ax.set_yticklabels([f"{D:g}" if ylabel else "" for D in dec])
    ax.tick_params(which="both", length=0)
    ax.minorticks_off()
    if xlabel:
        ax.set_xlabel("relative noise (%)")
    if ylabel:
        ax.set_ylabel("window width (decades)")
    ax.set_title(f"({letter}) {label}", fontsize=7.5, loc="left", pad=3)
    return im


def panel_grid(panels, nrows, name, bars, height):
    """bars: list of (rows, label); one colour bar spans the given rows."""
    fig, axs = plt.subplots(nrows, 2, figsize=(TEXTWIDTH_IN, height))
    fig.subplots_adjust(left=0.1, right=0.86, bottom=0.36 / height,
                        top=1 - 0.24 / height, wspace=0.2, hspace=0.9 / (height / nrows))
    ims = {}
    for k, (ax, panel) in enumerate(zip(axs.ravel(), panels)):
        Z, dec, noi, cmap, label = panel[:5]
        flags = panel[5] if len(panel) > 5 else None
        ims[k // 2] = heat(ax, Z, dec, noi, cmap, label, "abcdef"[k],
                           xlabel=(k // 2 == nrows - 1), ylabel=(k % 2 == 0), flags=flags)
    for rows, cbar_label in bars:
        top, bot = axs[rows[0], 1].get_position(), axs[rows[-1], 1].get_position()
        cax = fig.add_axes([bot.x1 + 0.02, bot.y0, 0.018, top.y1 - bot.y0])
        cb = fig.colorbar(ims[rows[0]], cax=cax)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
        cb.set_ticklabels(["0", "25", "50", "75", "100"])
        cb.set_label(cbar_label)
        cb.ax.tick_params(direction="in", length=2.5, labelsize=7.5)
        cb.ax.minorticks_off()
    save(fig, name)


def main():
    use_style()
    r5, d5, n5 = load("5P")
    rs, ds, ns = load("5P-sep")
    rg, dg, ng = load("GB")
    panel_grid([
        (grid(r5, d5, n5, share_picked), d5, n5, CMAP_GOOD, "5P: true model picked",
         flag_grid("5P", d5, n5)),
        (grid(r5, d5, n5, share_close), d5, n5, CMAP_GOOD,
         r"5P: true model within $\Delta$AICc $<$ 2"),
        (grid(rs, ds, ns, share_picked), ds, ns, CMAP_GOOD, "separated 5P: true model picked",
         flag_grid("5P-sep", ds, ns)),
        (grid(rg, dg, ng, share_picked), dg, ng, CMAP_GOOD, "GB: true model picked",
         flag_grid("GB", dg, ng)),
    ], 2, "fig6_window_select", [((0, 1), "share of data sets (%)")], 4.6)
    panel_grid([
        (grid(r5, d5, n5, tau0_err("tau0_winner")), d5, n5, CMAP_ERR,
         "5P: AICc winner"),
        (grid(r5, d5, n5, tau0_err("tau0_5p")), d5, n5, CMAP_ERR,
         "5P: forced 5P fit"),
        (grid(rs, ds, ns, tau0_err("tau0_winner")), ds, ns, CMAP_ERR,
         "separated 5P: AICc winner"),
        (grid(rg, dg, ng, tau0_err("tau0_winner")), dg, ng, CMAP_ERR,
         "GB: AICc winner"),
        (grid(r5, d5, n5, tau0_fail("tau0_winner")), d5, n5, CMAP_FAIL,
         "5P: AICc winner"),
        (grid(r5, d5, n5, tau0_fail("tau0_5p")), d5, n5, CMAP_FAIL,
         "5P: forced 5P fit"),
    ], 3, "fig7_window_tau0", [((0, 1), r"median $\tau_0$ error (%)"),
                               ((2,), r"error $>$ 50% (% of sets)")], 5.65)


if __name__ == "__main__":
    main()
