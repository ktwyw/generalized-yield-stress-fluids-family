#!/usr/bin/env python3
"""Fig. 8: measured example, the local flow curve of an aqueous foam.

Data: 152 points digitized from Fig. 3b of Ovarlez, Krishan & Cohen-Addad
(2010); marker shape = acquisition series, as in the source figure
(results/foam_example.json, results/foam_example_curves.npz, written by
scripts/foam_example.py).
(a) data and start-free fits of the members, extended below the sampled range
    (shaded) to 1e-3 1/s;
(b) yield stress reported by each member against its AICc difference from the
    selected member; the band marks dAICc < 2, open symbols fits excluded by
    the edge rule;
(c) steady laminar pipe flow predicted by the members: apparent wall shear
    rate 4Q/(pi R^3) against the wall shear stress;
(d) wall shear stress (proportional to the pressure gradient) needed for a
    given flow rate, relative to the HB prediction.
Shaded in every panel: the measured range (shear rates in a and d, stresses in
c, dAICc < 2 in b).  Panels (c) and (d) use the line styles of the legend in (a).
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from style import (BLUE, GREEN, MODEL_STYLE, ORANGE, PINK, RESULTS, TEXTWIDTH_IN,
                   panel_label, save, use_style)

MARK = {"circle": "o", "diamond": "D", "square": "s", "triangle_down": "v",
        "triangle_left": "<", "triangle_right": ">", "triangle_up": "^"}
CURVES = [("HB", ORANGE, "-.", "HB (selected)"), ("GC", BLUE, (0, (5, 2)), "GC = 5P fit"),
          ("HC", PINK, ":", "HC"), ("T0", GREEN, (0, (8, 3)), r"T0, $n \to 0$ (excluded)")]
COL = {k: v["color"] for k, v in MODEL_STYLE.items()}


def main():
    use_style()
    res = json.loads((RESULTS / "foam_example.json").read_text())
    d = np.load(RESULTS / "foam_example_curves.npz")
    gd, tau, grp, g = d["gd"], d["tau"], d["grp"], d["g"]
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.95))
    (ax1, ax2), (ax3, ax4) = axs
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.085, top=0.965, wspace=0.32, hspace=0.36)

    ax1.axvspan(gd.min(), gd.max(), color="0.92", lw=0, zorder=0)
    for s, mk in MARK.items():
        sel = grp == s
        ax1.plot(gd[sel], tau[sel], mk, ms=3.2, mfc="white", mec="0.35", mew=0.7, zorder=2)
    for key, col, ls, lab in CURVES:
        ax1.plot(g, d[key], color=col, ls=ls, label=lab, zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-3, 100)
    ax1.set_ylim(0, 90)
    ax1.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
    ax1.set_ylabel(r"shear stress $\tau$ (Pa)")
    ax1.text(0.04, 4, "sampled range", fontsize=7.5, color="0.3")
    ax1.legend(loc="upper left", fontsize=7.5)

    ax2.axvspan(-0.5, 2.0, color="0.92", lw=0, zorder=0)
    for t in res["table"]:
        if t["dAICc"] > 15:
            continue
        open_ = t["excluded"]
        ax2.plot(t["dAICc"], t["tau0"], "o", ms=5.5, color=COL[t["model"]],
                 mfc="white" if open_ else COL[t["model"]], mew=1.2, zorder=3)
    lab_pos = {"HB": (0.25, -3.4), "GB": (0.3, -0.9), "GC": (0.25, 1.0), "5P": (0.3, 0.9),
               "HC": (-0.95, -3.6), "T0": (-0.4, 1.6)}
    for t in res["table"]:
        if t["dAICc"] > 15:
            continue
        dx, dy = lab_pos.get(t["model"], (0.3, 1.0))
        name = t["model"]
        ax2.text(t["dAICc"] + dx, t["tau0"] + dy, name, fontsize=7.5)
    ax2.set_xlim(-0.5, 10.5)
    ax2.set_ylim(-3, 40)
    ax2.set_xlabel(r"$\Delta$AICc from the selected member")
    ax2.set_ylabel(r"reported yield stress $\tau_0$ (Pa)")
    ax2.text(0.05, 37, r"$\Delta$AICc $< 2$", fontsize=7.5, color="0.3")
    tw, ga = d["tw"], d["ga"]
    for key, col, ls, lab in CURVES:
        ax3.plot(tw, d[f"pipe_{key}"], color=col, ls=ls, label=lab)
        ax4.plot(ga, d[f"rel_{key}"], color=col, ls=ls)
    ax3.set_yscale("log")
    ax3.set_xlim(26, 90)
    ax3.set_ylim(1e-4, 30)
    ax3.axvspan(float(tau.min()), float(tau.max()), color="0.92", lw=0, zorder=0)
    ax3.set_xlabel(r"wall shear stress $\tau_w$ (Pa)")
    ax3.set_ylabel(r"$4Q/\pi R^3$ (s$^{-1}$)")
    ax3.text(60, 2e-4, "measured stresses", fontsize=7.5, color="0.3", ha="center")
    ax4.axhline(0.0, color="0.45", lw=0.8)
    ax4.axvspan(float(gd.min()), float(gd.max()), color="0.92", lw=0, zorder=0)
    ax4.text(0.35, -11.2, "measured shear rates", fontsize=7.5, color="0.3", ha="center")
    ax4.set_xscale("log")
    ax4.set_xlim(1e-3, 30)
    ax4.set_ylim(-12, 4)
    ax4.set_xlabel(r"$4Q/\pi R^3$ (s$^{-1}$)")
    ax4.set_ylabel(r"$\tau_w/\tau_{w,\mathrm{HB}} - 1$ (%)")
    panel_label(ax1, "a", dx=-0.17)
    panel_label(ax2, "b", dx=-0.17)
    panel_label(ax3, "c", dx=-0.17)
    panel_label(ax4, "d", dx=-0.17)
    save(fig, "fig8_foam")


if __name__ == "__main__":
    main()
