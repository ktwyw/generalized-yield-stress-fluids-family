#!/usr/bin/env python3
"""Fig. 3: how the consistency-determinant method finds n and m.

Data: 5P model (tau0 = 5 Pa, mu_p = 0.1 Pa s, K = 1 Pa^m s^n, m = 0.5, n = 0.2)
on 57 rates over 7 decades with 1% noise (results/method_n_scan.npz and
results/method_landscape.npz).
(a) weighted sum of squares S_w(n | m) at the fixed true m = 0.5, minimised over
    the three linear coefficients, divided by its minimum;
(b) the consistency determinant F(n) at the same m, shown as
    sign(F) |F/max|F||^(1/4) so that its zeros are visible;
(c) the exact objective S over the (m, n) plane (coefficients fitted at every
    point), as log10(S/S_min); dots: the genuine roots n*(m) of the determinant
    that the method follows; dashed: n = m, where F has a spurious zero;
    hatched: the edge band n < n_min + epsilon = 0.05.  The vertical valley near
    m = 0.33 is the face K -> 0, where the fit is a Heinz-Casson curve and n
    does not matter;
(d) the profile S(m), the lowest S at each m of the 77-point grid, divided by
    its minimum; between m = 0.29 and 0.38 the determinant has no genuine root
    inside the search box, so the profile has (almost) no values there.
Markers: square, the start-free fit; plus, the true parameters.
"""
import numpy as np
import matplotlib.pyplot as plt

from style import BLACK, GREY, RESULTS, TEXTWIDTH_IN, VERMILLION, light_cmap, panel_label, save, use_style

CMAP = light_cmap("GnBu", 0.0, 0.62).reversed()   # valley coloured, high S near white


def scaled(F):
    return np.sign(F) * np.abs(F / np.max(np.abs(F))) ** 0.25


def main():
    use_style()
    d = np.load(RESULTS / "method_n_scan.npz")
    L = np.load(RESULTS / "method_landscape.npz")
    n, m0 = d["n"], float(d["m_fixed"])
    sel = n <= 0.8
    n = n[sel]
    fit = d["fit_noisy"]                    # tau0, mu_p, K, m, n, S
    root = float(d["roots_noisy"][0])
    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.3))
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.095, top=0.955, wspace=0.34, hspace=0.38)
    (axS, axF), (axL, axP) = axs
    col = VERMILLION
    gap = np.abs(n - m0) < 0.012          # the two power-law columns coincide at n = m

    # (a) S_w(n | m = 0.5)
    Sw = d["S_noisy"][sel]
    axS.plot(n, np.where(gap, np.nan, Sw / np.nanmin(Sw)), color=col)
    axS.plot([root], [Sw[np.argmin(np.abs(n - root))] / np.nanmin(Sw)], "s", mfc="white", mec=col, ms=5)
    axS.set_yscale("log")
    axS.set_ylabel(r"$S_w(n;\, m = 0.5)\,/\,S_{w,\min}$")

    # (b) the determinant
    Fn = scaled(d["F_noisy"][sel])
    axF.axhline(0.0, color=GREY, lw=0.8)
    axF.plot(n, np.where(gap, np.nan, Fn), color=col)
    axF.plot([root], [0], "s", mfc="white", mec=col, ms=5, label=r"genuine root, $dS_w/dn = 0$")
    axF.plot([m0], [0], "x", color=BLACK, ms=6, mew=1.3, label=r"spurious root, $n = m$")
    axF.set_ylim(-1.1, 1.1)
    axF.set_ylabel(r"scaled $F(n;\, m = 0.5)$")
    axF.legend(loc="lower left", fontsize=7, handlelength=1.2, frameon=True, facecolor="white",
               framealpha=0.9, edgecolor="none")
    for ax in (axS, axF):
        ax.axvspan(0, 0.05, color="0.9", lw=0, zorder=0)
        ax.axvline(0.2, color=BLACK, lw=0.8, ls=":")
        ax.axvline(m0, color=GREY, lw=0.8, ls="-.")
        ax.set_xlim(0.0, 0.8)
        ax.set_xlabel(r"exponent $n$")
    axS.text(0.21, 0.93, "true $n$", transform=axS.get_xaxis_transform(), fontsize=7, va="top")
    axS.text(m0 + 0.015, 0.93, "$n = m$", transform=axS.get_xaxis_transform(), fontsize=7, va="top",
             color="0.3")

    # (c) the (m, n) landscape
    M, Nn, S = L["m"], L["n"], L["S"]
    Z = np.log10(S / np.nanmin(S))
    lev = np.linspace(0, 3, 13)
    cs = axL.contourf(M, Nn, np.clip(Z, 0, 3), levels=lev, cmap=CMAP)
    axL.contour(M, Nn, Z, levels=[0.1, 0.5, 1, 2], colors="0.45", linewidths=0.5)
    axL.fill_between([0.1, 2.0], 0.02, 0.05, facecolor="none", edgecolor="0.4", hatch="////", lw=0)
    axL.plot([0.1, 1.2], [0.1, 1.2], color=BLACK, ls="--", lw=1.0)
    axL.plot(L["branch_m"], L["branch_n"], ".", color=BLACK, ms=1.8)
    axL.plot(fit[3], fit[4], "s", mfc="white", mec=col, ms=5.5, mew=1.3)
    axL.plot(0.5, 0.2, "+", color=BLACK, ms=7, mew=1.3)
    axL.text(0.97, 1.12, "$n = m$", fontsize=7, rotation=0, ha="right")
    axL.text(1.95, 0.075, r"edge $n \to 0$", fontsize=7, ha="right", va="bottom")
    axL.text(1.0, 0.33, r"roots $n^*(m)$", fontsize=7, ha="left")
    axL.text(0.37, 0.98, r"$K \to 0$ (HC)", fontsize=7, ha="left", va="center")
    axL.set_xlim(0.1, 2.0)
    axL.set_ylim(0.02, 1.2)
    axL.set_xlabel(r"exponent $m$")
    axL.set_ylabel(r"exponent $n$")
    cax = axL.inset_axes([0.62, 0.86, 0.33, 0.04])
    cb = fig.colorbar(cs, cax=cax, orientation="horizontal", ticks=[0, 1, 2, 3])
    cb.set_label(r"$\log_{10}(S/S_{\min})$", fontsize=6.5, labelpad=1)
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
    cb.ax.minorticks_off()

    # (d) the profile over m
    pm, ps = d["prof_m_noisy"], d["prof_S_noisy"]
    axP.plot(pm, ps / ps.min(), color=col, marker="o", ms=1.6)
    axP.plot([fit[3]], [fit[5] / ps.min()], "s", mfc="white", mec=col, ms=5, label="start-free fit")
    axP.axvline(0.5, color=BLACK, lw=0.8, ls=":")
    axP.text(0.52, 0.93, "true $m$", transform=axP.get_xaxis_transform(), fontsize=7, va="top")
    axP.set_yscale("log")
    axP.set_xlim(0.1, 2.0)
    axP.set_xlabel(r"exponent $m$")
    axP.set_ylabel(r"profile $\hat S(m)\,/\,\hat S_{\min}$")
    axP.legend(loc="lower right", fontsize=7)
    for ax, l in zip(axs.ravel(), "abcd"):
        panel_label(ax, l, dx=-0.25)
    save(fig, "fig3_method")


if __name__ == "__main__":
    main()
