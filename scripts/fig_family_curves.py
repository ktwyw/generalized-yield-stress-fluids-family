#!/usr/bin/env python3
"""Fig. 2: the members of the five-parameter family and the structure of the model.

Analytical curves with illustrative parameters (results/family_curves.npz).
(a) Flow curves of the members with a yield stress (tau0 = 5 Pa).  The GC curve
    is the 5P example with mu_p = 0, so that the two differ only by the plastic
    term.
(b) Apparent viscosity tau/gdot of the members without a yield stress: T0 with
    m > 0, and T0 with m < 0, the Carreau-Yasuda model with eta_inf = 0; the 5P
    curve of (a) in grey for comparison.
(c) Share of each of the three terms in tau^m for the 5P test fluid
    (tau0 = 5 Pa, mu_p = 0.1 Pa s, K = 1, m = 0.5, n = 0.2; solid) and for the
    fluid with separated crossovers (mu_p = 0.01 Pa s; dashed).  Markers on the
    top axis: crossover rates where two terms are equal.
(d) Local slope d ln tau / d ln gdot = (1/m) sum_j w_j p_j of the same two
    fluids, with p = (0, m, n) and w_j the shares of (c).  The slope never
    decreases; the power-law term dominates, with slope near n/m = 0.4, only
    for the separated fluid and only over about 1.6 decades.
"""
import numpy as np
import matplotlib.pyplot as plt

from style import GREY, MODEL_STYLE, RESULTS, TERM_STYLE, TEXTWIDTH_IN, panel_label, save, use_style

STYLE = {   # colour from MODEL_STYLE; line style and width chosen for greyscale
    "5P": dict(ls="-", lw=2.0, label="5P"),
    "GC": dict(ls=(0, (5, 2)), lw=1.5, label=r"GC (5P with $\mu_p = 0$)"),
    "GB": dict(ls="-", lw=1.1, label="GB"),
    "HB": dict(ls="-.", lw=1.5, label="HB"),
    "HC": dict(ls=":", lw=1.8, label="HC"),
    "T0": dict(ls=(0, (8, 3)), lw=1.5, label=r"T0, $m > 0$"),
    "CY": dict(ls=(0, (6, 1.5, 1, 1.5, 1, 1.5)), lw=1.5,
               label=r"T0, $m < 0$ (CY, $\eta_\infty = 0$)"),
}


def main():
    use_style()
    d = np.load(RESULTS / "family_curves.npz")
    gd = d["gd"]
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.45))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.09, top=0.955, wspace=0.36, hspace=0.38)
    (ax1, ax2), (ax3, ax4) = axs

    # (a) members with a yield stress
    for k in ("5P", "GC", "GB", "HB", "HC"):
        ax1.plot(gd, d[k], **dict(STYLE[k], color=MODEL_STYLE[k]["color"]))
    ax1.axhline(5.0, color="0.45", lw=0.8, ls=":", zorder=0)
    ax1.text(2e1, 4.2, r"$\tau_0 = 5$ Pa", fontsize=7.5, color="0.3", va="top")
    ax1.set_ylim(1, 3e3)
    ax1.set_ylabel(r"shear stress $\tau$ (Pa)")
    ax1.legend(loc="upper left", handlelength=2.8, fontsize=7)

    # (b) members without a yield stress, as apparent viscosity
    ax2.plot(gd, d["5P"] / gd, color="0.75", lw=1.2, label="5P of (a)")
    for k in ("T0", "CY"):
        ax2.plot(gd, d[k] / gd, **dict(STYLE[k], color=MODEL_STYLE["T0"]["color"]))
    ax2.axhline(100.0, color="0.45", lw=0.8, ls=":", zorder=0)
    ax2.text(2e1, 135, r"$\eta_0$ of CY", fontsize=7.5, color="0.3")
    ax2.set_ylim(1e-2, 1e5)
    ax2.set_ylabel(r"apparent viscosity $\tau/\dot\gamma$ (Pa s)")
    ax2.legend(loc="upper right", handlelength=2.8, fontsize=7)

    # (c) shares of the three terms of tau^m
    names = ("yield", "plastic", "power")
    for j, t in enumerate(names):
        col = TERM_STYLE[t]["color"]
        ax3.plot(gd, d["w_base"][j], color=col, lw=1.6, ls="-")
        ax3.plot(gd, d["w_sep"][j], color=col, lw=1.3, ls="--")
    for tag, mk in (("base", dict(marker="v", mfc="0.2", mec="0.2")),
                    ("sep", dict(marker="v", mfc="white", mec="0.2"))):
        cr = d[f"cross_{tag}"]
        ax3.plot(cr, np.full(cr.size, 1.035), ls="none", ms=4.5, clip_on=False, **mk)
    ax3.set_ylim(0, 1.0)
    ax3.set_ylabel(r"share of $\tau^m$")
    for t, (x, y, ha) in {"yield": (4e-4, 0.66, "left"), "plastic": (8e3, 0.93, "right"),
                          "power": (1.3e-4, 0.30, "left")}.items():
        ax3.text(x, y, TERM_STYLE[t]["label"].split(" term")[0] + " term", color=TERM_STYLE[t]["color"],
                 fontsize=7.5, ha=ha, va="center")
    # line styles (solid: 5P test fluid; dashed: separated crossovers) as in the legend of (d)

    # (d) local slope
    m, n = 0.5, 0.2
    ws = d["w_sep"]
    dom = ws[2] > np.maximum(ws[0], ws[1])          # power-law term largest
    ax4.axvspan(gd[dom].min(), gd[dom].max(), color="0.92", lw=0, zorder=0)
    ax4.plot(gd, d["slope_base"], color="black", lw=1.6, label="5P test fluid")
    ax4.plot(gd, d["slope_sep"], color="black", lw=1.3, ls="--", label="separated crossovers")
    for yv, txt, x, ha in ((0.0, "yield plateau, 0", 0.3, "left"),
                           (n / m, r"power law, $n/m$", 1.3e-4, "left"),
                           (1.0, "plastic, 1", 1.3e-4, "left")):
        ax4.axhline(yv, color=GREY, lw=0.7, ls=":", zorder=0)
        ax4.text(x, yv + 0.022, txt, fontsize=7, color="0.3", va="bottom", ha=ha)
    ax4.text(np.sqrt(gd[dom].min() * gd[dom].max()), 1.03, "power law\nlargest",
             fontsize=6.5, color="0.3", ha="center", va="bottom")
    ax4.set_ylim(-0.05, 1.2)
    ax4.set_ylabel(r"local slope $d\ln\tau/d\ln\dot\gamma$")
    ax4.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7, handlelength=2.4)

    for ax in axs.ravel():
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1e4)
        ax.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
    for ax in (ax1, ax2):
        ax.set_yscale("log")
    for ax, l in zip(axs.ravel(), "abcd"):
        panel_label(ax, l, dx=-0.25)
    save(fig, "fig2_family_curves")


if __name__ == "__main__":
    main()
