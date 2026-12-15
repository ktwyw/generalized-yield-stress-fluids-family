#!/usr/bin/env python3
"""Fig. 9: concentrated emulsions of Caggioni et al. (2020), 1-100 1/s.

Reads results/emulsion_example.json and results/emulsion_example_curves.npz
(scripts/emulsion_example.py).
(a), (b) digitized flow curves of the 75 and 85 wt.% emulsions at 20, 30 and
    40 C (markers), with the HB and CTS fits and the member selected by AICc
    under the edge rule (solid, its colour from Fig. 1), extended outside the
    fitted range (shaded);
(c) dAICc of HB and CTS for each curve, with all 21 points (filled) and
    without the point at 100 1/s (20 points, open); dotted lines at 2 and 10;
(d) yield stress reported by each member for each curve; filled symbols:
    members with dAICc < 2 under the edge rule, open: the others.
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from style import MODEL_STYLE, RESULTS, TEXTWIDTH_IN, panel_label, save, use_style

KEYS = ["75_20", "75_30", "75_40", "85_20", "85_30", "85_40"]
MARK = {20: "o", 30: "s", 40: "^"}
SHADE = {20: "0.15", 30: "0.45", 40: "0.70"}


def main():
    use_style()
    res = json.loads((RESULTS / "emulsion_example.json").read_text())
    c = np.load(RESULTS / "emulsion_example_curves.npz")
    g = c["g"]
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 5.0))
    (ax1, ax2), (ax3, ax4) = axs
    fig.subplots_adjust(left=0.10, right=0.965, bottom=0.085, top=0.965, wspace=0.32, hspace=0.34)
    for ax, oil in ((ax1, 75), (ax2, 85)):
        ax.axvspan(0.1, 1.0, color="0.92", lw=0, zorder=0)
        ax.axvspan(100.0, 1000.0, color="0.92", lw=0, zorder=0)
        for T in (20, 30, 40):
            k = f"{oil}_{T}"
            r = res[k]
            ax.plot(c[f"{k}__gd"], c[f"{k}__tau"], MARK[T], ms=3.6, mfc="white", mec=SHADE[T], mew=0.9,
                    zorder=4, label=f"{T} °C")
            ax.plot(g, c[f"{k}__fit_HB"], color=MODEL_STYLE["HB"]["color"], ls="--", lw=1.1, zorder=2)
            ax.plot(g, c[f"{k}__fit_CTS"], color=MODEL_STYLE["CTS"]["color"], ls="-.", lw=1.1, zorder=2)
            w = r["winner"]
            ax.plot(g, c[f"{k}__fit_{w}"], color=MODEL_STYLE[w]["color"], ls="-", lw=1.4, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 1000)
        ax.set_xlabel(r"shear rate $\dot\gamma$ (s$^{-1}$)")
        ax.set_ylabel(r"shear stress $\tau$ (Pa)")
        def name(T):
            e = res[f"{oil}_{T}"]
            w = [t for t in e["table"] if t["model"] == e["winner"]][0]
            return e["winner"] + (r"$^\dagger$" if "at bound" in w["flags"] else "")
        sel = ", ".join(f"{T} °C {name(T)}" for T in (20, 30, 40))
        ax.text(0.965, 0.04, "selected: " + sel, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4)
        ax.set_title(f"{oil} wt.% oil", fontsize=8, loc="left")
    ax1.set_ylim(2, 800)
    ax2.set_ylim(5, 1500)
    h, l = ax1.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=MODEL_STYLE["HB"]["color"], ls="--", lw=1.1),
          Line2D([], [], color=MODEL_STYLE["CTS"]["color"], ls="-.", lw=1.1),
          Line2D([], [], color="0.2", ls="-", lw=1.4)]
    l += ["HB", "CTS", "selected"]
    ax1.legend(h, l, loc="upper left", fontsize=7, ncol=2, columnspacing=1.0)

    x = np.arange(len(KEYS))
    for name, dx, mk in (("HB", -0.12, "D"), ("CTS", 0.12, "o")):
        col = MODEL_STYLE[name]["color"]
        full = [res[k][f"d{name}"] for k in KEYS]
        drop = [res[k]["drop_last"][f"d{name}"] for k in KEYS]
        ax3.plot(x + dx, full, mk, color=col, ms=4.5, label=f"{name}, 21 points")
        ax3.plot(x + dx, drop, mk, color=col, ms=4.5, mfc="white", label=f"{name}, 20 points")
    for yv in (2, 10):
        ax3.axhline(yv, color="0.5", ls=":", lw=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels([k.replace("_", "/") for k in KEYS], fontsize=7)
    ax3.set_xlabel("oil (wt.%) / temperature (°C)")
    ax3.set_ylabel(r"$\Delta$AICc")
    ax3.set_ylim(-1.5, 62)
    ax3.legend(loc="upper left", fontsize=6.8, ncol=2, columnspacing=0.6, handletextpad=0.2)

    members = ["HB", "CTS", "GB", "GC", "HC", "5P", "T0"]
    offs = np.linspace(-0.3, 0.3, len(members))
    for mname, dx in zip(members, offs):
        col = MODEL_STYLE[mname]["color"]
        for i, k in enumerate(KEYS):
            row = [t for t in res[k]["table"] if t["model"] == mname]
            if not row:
                continue
            t = row[0]
            ok = (not t["excluded"]) and t["dAICc"] < 2
            ax4.plot(i + dx, t["tau0"], "o", ms=4, color=col, mfc=col if ok else "white", mew=0.9)
        # legend entry: the member colour only (the fill is explained in the caption)
        ax4.plot([], [], "o", ms=4, color=col, mfc=col, mew=0.9, label=mname)
    ax4.set_xticks(x)
    ax4.set_xticklabels([k.replace("_", "/") for k in KEYS], fontsize=7)
    ax4.set_xlabel("oil (wt.%) / temperature (°C)")
    ax4.set_ylabel(r"reported yield stress $\tau_0$ (Pa)")
    ax4.set_ylim(-0.8, 19)
    ax4.legend(loc="upper left", fontsize=7, ncol=4, columnspacing=0.8, handletextpad=0.2)
    for ax, lt in zip((ax1, ax2, ax3, ax4), "abcd"):
        panel_label(ax, lt, dx=-0.17)
    save(fig, "fig9_emulsions")


if __name__ == "__main__":
    main()
