#!/usr/bin/env python3
"""Fig. 5: a weak power law imitating a yield stress.

(a) One synthetic data set from the 5P model (tau0 = 5 Pa, mu_p = 0.1 Pa s,
    K = 1 Pa s^n, m = 0.5, n = 0.2): 41 rates over 5 decades, 0.5% noise
    (results/degenerate_example.npz).  Two start-free fits: the full 5P model
    and the tau0 = 0 member, whose exponent n sits on the lower bound n -> 0;
    both fit the data with the same rms residual.  The sampled range of rates
    is shaded; everything to its left is extrapolation.
(b) The converse, for fluids without a yield stress (results/imitation_map.csv,
    scripts/imitation_map.py): tau^0.5 = (0.1 gdot)^0.5 + gdot^n with 3% noise,
    8 rates per decade, windows of D decades centred on 3.16 1/s, 10 data sets
    per cell.  Colour: median yield stress of the member selected with the edge
    rule, as a percentage of the lowest true stress in the window (0 for a
    member without a yield stress).  Number: data sets in which the flag fires.
"""
import csv

import numpy as np
import matplotlib.pyplot as plt

from style import BLACK, MODEL_STYLE, RESULTS, TEXTWIDTH_IN, light_cmap, panel_label, save, use_style

CMAP = light_cmap("YlOrRd", 0.0, 0.70)


def main():
    use_style()
    d = np.load(RESULTS / "degenerate_example.npz")
    gd, tau, g = d["gd"], d["tau"], d["gfine"]
    t0, p5 = d["t0"], d["p5"]      # tau0, mu_p, K, m, n, S, AICc
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.75))
    fig.subplots_adjust(left=0.085, right=0.915, bottom=0.2, top=0.93, wspace=0.32)

    ax1.axvspan(gd.min(), gd.max(), color="0.92", zorder=0, lw=0)
    ax1.plot(g, d["tau_true"], color="0.3", ls=":", lw=1.8, label="true 5P curve")
    ax1.plot(g, d["tau_5p"], color=BLACK, ls="-",
             label=rf"5P fit, $\tau_0 = {p5[0]:.2f}$ Pa")
    ax1.plot(g, d["tau_t0"], color=MODEL_STYLE["T0"]["color"], ls="--",
             label=rf"$\tau_0 = 0$ fit, $n = {t0[4]:.2f}$")
    ax1.plot(gd, tau, "o", ms=3.5, mfc="white", mec=BLACK, mew=0.8, label="synthetic data")
    ax1.set_xscale("log")
    ax1.set_xlim(1e-5, 1e2)
    ax1.set_ylim(0, 20)
    ax1.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
    ax1.set_ylabel(r"shear stress $\tau$ (Pa)")
    ax1.text(2e-1, 1.2, "sampled\nrange", fontsize=7.5, color="0.3", va="bottom")
    ax1.text(1.5e-5, 19.3, "low-rate extrapolation", fontsize=7.5, color="0.3", va="top")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), fontsize=7.5)

    # (b) fluids without a yield stress: apparent yield stress and the flag
    rows = list(csv.DictReader(open(RESULTS / "imitation_map.csv")))
    ns = sorted({float(r["n"]) for r in rows})
    ds = sorted({int(r["decades"]) for r in rows})
    Z = np.zeros((len(ds), len(ns)))
    Fl = np.zeros_like(Z, dtype=int)
    for i, D in enumerate(ds):
        for j, n in enumerate(ns):
            c = [r for r in rows if int(r["decades"]) == D and float(r["n"]) == n]
            Z[i, j] = np.median([float(r["tau0_pct_lowest"]) for r in c])
            Fl[i, j] = sum(r["flag"] == "True" for r in c)
    im = ax2.imshow(np.clip(Z, 0, 100), origin="lower", cmap=CMAP, vmin=0, vmax=100,
                    aspect="auto", interpolation="nearest")
    for i in range(len(ds)):
        for j in range(len(ns)):
            ax2.text(j, i, f"{Fl[i, j]}", ha="center", va="center", fontsize=7,
                     color="black" if Fl[i, j] else "0.45")
    ax2.set_xticks(range(len(ns)))
    ax2.set_xticklabels([f"{n:g}" for n in ns], fontsize=7, rotation=40, ha="right",
                        rotation_mode="anchor")
    ax2.set_yticks(range(len(ds)))
    ax2.set_yticklabels([str(D) for D in ds])
    ax2.tick_params(which="both", length=0)
    ax2.minorticks_off()
    ax2.set_xlabel(r"true exponent $n$ (no yield stress)")
    ax2.set_ylabel("window width (decades)")
    cb = fig.colorbar(im, ax=ax2, fraction=0.06, pad=0.03, ticks=[0, 25, 50, 75, 100])
    cb.set_label(r"apparent $\tau_0$ (% of lowest stress)", fontsize=7.5)
    cb.ax.tick_params(direction="in", length=2.5, labelsize=7)
    cb.ax.minorticks_off()
    panel_label(ax1, "a", dx=-0.15)
    panel_label(ax2, "b", dx=-0.2)
    save(fig, "fig5_degenerate")


if __name__ == "__main__":
    main()
