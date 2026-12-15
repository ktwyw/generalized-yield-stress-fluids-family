#!/usr/bin/env python3
"""Graphical abstract (journal submission only, not a figure of the paper).

Two panels from the archived foam example (results/foam_example_curves.npz,
written by scripts/foam_example.py), with the line styles of Fig. 8:
left, the digitized foam flow curve and the start-free fits of four members,
extended below the sampled range (shaded); right, the apparent wall shear rate
of steady laminar pipe flow predicted by the same members, with the measured
stresses shaded.  Size 13.3 cm x 6.5 cm, saved as PDF and as a 300-dpi PNG
(about 1570 x 770 pixels, above Elsevier's minimum of 1328 x 531).
"""
import numpy as np
import matplotlib.pyplot as plt

from style import BLUE, GREEN, ORANGE, PINK, RESULTS, FIGURES, use_style

CURVES = [("HB", ORANGE, "-.", "Herschel–Bulkley (selected)"),
          ("GC", BLUE, (0, (5, 2)), "generalized Casson"),
          ("HC", PINK, ":", "Heinz–Casson"),
          ("T0", GREEN, (0, (8, 3)), r"no yield stress, $n \to 0$ (not ranked)")]


def main():
    use_style()
    d = np.load(RESULTS / "foam_example_curves.npz")
    gd, tau, g = d["gd"], d["tau"], d["g"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.3 / 2.54, 6.5 / 2.54))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.335, top=0.9, wspace=0.34)

    ax1.axvspan(gd.min(), gd.max(), color="0.92", lw=0, zorder=0)
    ax1.plot(gd, tau, "o", ms=2.6, mfc="white", mec="0.35", mew=0.6, zorder=2, label="foam data")
    for key, col, ls, lab in CURVES:
        ax1.plot(g, d[key], color=col, ls=ls, label=lab, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-3, 100)
    ax1.set_ylim(0, 90)
    ax1.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
    ax1.set_ylabel(r"shear stress $\tau$ (Pa)")
    ax1.set_title("start-free fits of the members", loc="left", fontsize=8)
    ax1.text(0.04, 4, "measured range", fontsize=7, color="0.3")

    tw = d["tw"]
    for key, col, ls, lab in CURVES:
        ax2.plot(tw, d[f"pipe_{key}"], color=col, ls=ls)
    ax2.axvspan(float(tau.min()), float(tau.max()), color="0.92", lw=0, zorder=0)
    ax2.set_yscale("log")
    ax2.set_xlim(26, 90)
    ax2.set_ylim(1e-4, 30)
    ax2.set_xlabel(r"wall shear stress $\tau_w$ (Pa)")
    ax2.set_ylabel(r"pipe flow $4Q/\pi R^3$ (s$^{-1}$)")
    ax2.set_title("predicted pipe flow", loc="left", fontsize=8)
    ax2.text(60, 2e-4, "measured stresses", fontsize=7, color="0.3", ha="center")

    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.005), handlelength=2.6, columnspacing=1.0)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "graphical_abstract.pdf")
    fig.savefig(FIGURES / "graphical_abstract.png", dpi=300)
    print("figures/graphical_abstract.pdf/.png")


if __name__ == "__main__":
    main()
