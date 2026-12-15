#!/usr/bin/env python3
"""Fig. 4: the start-free 5P fit against 200 random-start fits.

Four test models, ten noisy data sets each (3% noise, 41 rates from 0.01 to
1000 1/s; results/multistart_5p.csv).  For every data set:
(a) relative difference between the lowest objective of 200 bounded
    trust-region fits from random starts and the start-free (SF) objective,
    (S_best - S_SF)/S_SF;
(b) successful starts: those with S <= S_SF (1 + 1e-6) + 1e-14, so a start
    that reaches a lower minimum also counts.  The number beside each group
    is how many of its ten data sets had no successful start.
Shaded in (a): the random starts end higher than the start-free fit.
Open symbol: the one data set where the best random start is lower; it lies
on a degenerate edge (n = 0.02, the lower bound).  Differences within
+-1e-8 are numerically zero.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

from style import GREY, RESULTS, TEXTWIDTH_IN, panel_label, save, use_style

# One colour and marker per generating parameter set (also named on the x axis).
# The GB set takes the GB member colour; the three 5P sets take colours from
# outside the member palette, and the marker shape keeps them apart in greyscale.
from style import VERMILLION
CASES = [("GB (m = 1)", "GB\n$m = 1$", VERMILLION, "o"),
         ("5P, m = 0.5", "5P\n$m = 0.5$", "#7570B3", "s"),
         ("5P, m = 0.7", "5P\n$m = 0.7$", "#1B9E77", "^"),
         ("5P, n > m (thick.)", "5P\n$n > m$", "#B8860B", "D")]


def main():
    use_style()
    rows = list(csv.DictReader(open(RESULTS / "multistart_5p.csv")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.6))
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.215, top=0.93, wspace=0.34)
    rng = np.random.default_rng(0)
    for i, (key, lab, col, mkr) in enumerate(CASES):
        sub = [r for r in rows if r["case"] == key]
        zero = sum(int(r["starts_reaching_ours"]) == 0 for r in sub)
        if zero:
            ax2.text(i + 0.25, 0, rf"$\times{zero}$", fontsize=7.5, color=col, va="center")
        for r in sub:
            x = i + rng.uniform(-0.18, 0.18)
            rel = float(r["S_multistart_min"]) / float(r["S_ours"]) - 1.0
            edge = r["multistart_best_on_degenerate_edge"] == "True" and rel < -1e-9
            mk = dict(marker=mkr, ms=4.5 if mkr != "D" else 4.0, color=col, mfc="white" if edge else col, ls="none",
                      alpha=1.0 if edge else 0.75)
            ax1.plot(x, rel, **mk)
            if edge:
                ax1.annotate(rf"${100 * rel:.2f}$%, $n = {float(r['n_multistart']):.2f}$",
                             xy=(x, rel), xytext=(x + 0.35, -1.5e-6), fontsize=7.5,
                             arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
            ax2.plot(x, int(r["starts_reaching_ours"]), **mk)
    ax1.set_yscale("symlog", linthresh=1e-8, linscale=0.6)
    ax1.axhline(0.0, color=GREY, lw=0.8)
    ax1.set_ylim(-1e-2, 1e-2)
    ax1.set_yticks([-1e-2, -1e-4, -1e-6, 0, 1e-6, 1e-4, 1e-2])
    ax1.set_ylabel(r"$(S_{\rm best} - S_{\rm SF})/S_{\rm SF}$")
    ax1.axhspan(1e-8, 1e-2, color="0.95", lw=0, zorder=0)
    ax1.text(0.97, 0.975, "random starts worse", transform=ax1.transAxes, fontsize=7,
             color="0.35", va="top", ha="right")
    ax1.text(0.97, 0.025, "random starts better", transform=ax1.transAxes, fontsize=7,
             color="0.35", va="bottom", ha="right")
    ax1.minorticks_off()
    ax2.set_ylim(-8, 208)
    ax2.set_ylabel("successful starts (of 200)")
    for yy in (0, 200):
        ax2.axhline(yy, color=GREY, lw=0.6, ls=":", zorder=0)
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(CASES)))
        ax.set_xticklabels([c[1] for c in CASES])
        ax.set_xlim(-0.6, len(CASES) - 0.4)
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlabel("generating parameter set")
    ax2.yaxis.set_minor_locator(plt.MultipleLocator(25))
    panel_label(ax1, "a", dx=-0.27)
    panel_label(ax2, "b", dx=-0.2)
    save(fig, "fig4_multistart")


if __name__ == "__main__":
    main()
