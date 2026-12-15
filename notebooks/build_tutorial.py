#!/usr/bin/env python3
"""Build notebooks/tutorial_yield_stress_family.ipynb (unexecuted).

    python notebooks/build_tutorial.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/tutorial_yield_stress_family.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Fitting a family of yield-stress models without starting values and recognizing an unresolved yield stress: tutorial

This notebook accompanies the paper *Fitting a family of yield-stress models without starting values and recognizing an unresolved yield stress* (Y. Wang, submitted to the Journal of Non-Newtonian Fluid Mechanics, 2026). It works through the method with the Python package `yieldfamily` of this repository:

1. the model family and its special cases;
2. the linear structure of the model and the consistency determinant, including the identity that locates its spurious roots;
3. a fit of one member without starting values;
4. model selection by AICc on a measured foam;
5. the edge rule and the flag for windows that cannot resolve a yield stress;
6. the pipe flow predicted by the supported members;
7. a second measured example: concentrated emulsions whose continuous phase changes viscosity with temperature;
8. a check of every number quoted in the paper.

Every cell runs in a few seconds. The same fits are available without installation in the browser app `web/yield_stress_family_fit.html`.
""")

code(r"""
import math, subprocess, sys, json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import yieldfamily as yf
from yieldfamily import core

mpl.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 8,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "axes.spines.top": True, "axes.spines.right": True, "lines.linewidth": 1.6,
                     "legend.frameon": False})
# one colour per member, as in the figures of the paper and in the browser app
COL = {"5P": "#000000", "GC": "#0072B2", "GB": "#D55E00", "T0": "#009E73", "HC": "#CC79A7",
       "HB": "#E69F00", "MB": "#767676", "CTS": "#56B4E9"}
print("numpy", np.__version__, "| repository:", ROOT.name)
""")

md(r"""
## 1. The model family

The five-parameter (5P) model writes a power of the shear stress as a sum of three terms,

$$\tau^m = \tau_0^m + (\mu_p\dot\gamma)^m + K\dot\gamma^n ,$$

a yield-stress term, a plastic-viscosity term whose rate exponent equals the stress exponent $m$, and a power-law term. Setting one or two parameters to fixed values gives the members fitted in this work:
""")

code(r"""
print(f"{'key':<5}{'k':>3}  {'basis of tau^m':<22}{'m':>8}{'n':>8}   member")
for s in core.MODELS:
    basis = " + ".join({"1": "A", "m": "B x^m", "n": "C x^n"}[t] for t in s["terms"])
    m = "free" if s["m"] is None else f"{s['m']:g}"
    n = "= m" if s["key"] == "HC" else ("m + a" if s.get("n_from_m") else ("free" if s.get("n") is None else f"{s['n']:g}"))
    if s.get("m_range") and s["m_range"][0] < 0:
        m = "< 0"
    print(f"{s['key']:<5}{s['k']:>3}  {basis:<22}{m:>8}{n:>8}   {s['label']}")
""")

md(r"""
GC is the model of Shul'man and of Ofoli and co-workers, GB the generalized Bingham model of Zhaidarbek et al. (2023), and T0 the member without a yield stress; T0 with $m = 1$ is the Sisko model and, with $m < 0$, the Carreau–Yasuda model with zero high-shear viscosity. HC is the Heinz–Casson model, in which the plastic and power-law terms merge. Casson ($m = 1/2$ in HC), Bingham and Robertson–Stiff (GC with $n = 1$) are special cases.

Members overlap. Squaring the Casson equation $\tau^{1/2} = \tau_0^{1/2} + (\mu_p\dot\gamma)^{1/2}$ gives $\tau = \tau_0 + \mu_p\dot\gamma + 2(\tau_0\mu_p)^{1/2}\dot\gamma^{1/2}$, which is a CTS and a GB curve; with $m = 1/2$ and $\mu_p = 0$ the Casson equation is also a GC curve with $n = 1/2$. The check below confirms that the four forms give the same stress to round-off, so on Casson data these members tie.
""")

code(r"""
g = np.geomspace(1e-3, 1e3, 61)
tau0, mup = 5.0, 0.1
casson = core.tau5p(g, tau0, mup, 0.0, 0.5, 0.5)                      # HC with m = 1/2
cts = core.tau5p(g, tau0, mup, 2 * math.sqrt(tau0 * mup), 1.0, 0.5)   # CTS (and GB with n = 1/2)
gc = core.tau5p(g, tau0, 0.0, math.sqrt(mup), 0.5, 0.5)               # GC with m = n = 1/2
print("max |CTS/Casson - 1| =", np.max(np.abs(cts / casson - 1)))
print("max |GC/Casson - 1|  =", np.max(np.abs(gc / casson - 1)))
""")

md(r"""
## 2. Linear structure and the consistency determinant

At fixed exponents the model is linear in its coefficients: with $y = \tau^m$,

$$y = A + B\dot\gamma^m + C\dot\gamma^n, \qquad A = \tau_0^m,\; B = \mu_p^m,\; C = K .$$

Shear rates are scaled by their geometric mean, $x = \dot\gamma/\dot\gamma_0$, for conditioning. The fit minimizes relative stress residuals. Because $\delta y = m\tau^{m-1}\delta\tau$, a relative stress error $\delta\tau/\tau$ corresponds to $\delta y/(m y)$, so at fixed $m$ we use the weighted sum of squares

$$S_w = \sum_i w_i\,\bigl(y_i - \textstyle\sum_j c_j\phi_j(x_i)\bigr)^2, \qquad w_i = \frac{1}{(m y_i)^2},$$

with basis functions $\phi_j \in \{1, x^m, x^n\}$ of the member. For each $n$ the coefficients follow from the normal equations $G\,c = b$, with Gram matrix $G_{jk} = \sum_i w_i\phi_j\phi_k$ and $b_j = \sum_i w_i\phi_j y_i$. Eliminating them gives the projected sum of squares $S_w(n)$. Its stationarity condition in $n$ is

$$\sum_i w_i\,\psi_i\,\bigl(y_i - \textstyle\sum_j c_j\phi_j(x_i)\bigr) = 0, \qquad \psi_i = x_i^n\ln x_i ,$$

which is linear in $c$ too. The normal equations and the stationarity condition together are $k+1$ homogeneous linear equations in $(c_1,\dots,c_k,-1)$, so they have a solution only where the bordered determinant

$$F(n) = \det\begin{pmatrix} G & -b \\ \Psi^{\mathsf T} & -\sum_i w_i\psi_i y_i\end{pmatrix}, \qquad \Psi_j = \sum_i w_i\phi_j\psi_i ,$$

vanishes. This extends Mullineux's determinant for the Herschel–Bulkley model to every member. Expanding the determinant by its last row and column gives the identity

$$2\,C\,F(n) = \det G\;\frac{dS_w}{dn},$$

so $F$ has the sign of $dS_w/dn$ wherever $C > 0$ and $G$ is non-singular. The next cell checks the identity on the foam data of Section 3.7 of the paper, for the Herschel–Bulkley member ($m = 1$).
""")

code(r"""
gd, tau = yf.load_csv(ROOT / "data" / "external" / "foam_sles_fig3b_digitized.csv")
o = np.argsort(gd); gd, tau = gd[o], tau[o]
x = gd / math.sqrt(gd.min() * gd.max())
m, terms = 1.0, ("1", "n")
y = tau ** m; w = 1 / (m * y) ** 2; sw = np.sqrt(w)

def projected(n):
    Phi = core._design(x, m, n, terms)
    c, *_ = np.linalg.lstsq(Phi * sw[:, None], y * sw, rcond=None)
    r = y - Phi @ c
    return float(np.sum(w * r * r)), c, Phi

print(f"{'n':>6} {'2 C F':>14} {'det G dS/dn':>14} {'ratio':>12}")
for n in (0.2, 0.37, 0.6, 1.2):
    S, c, Phi = projected(n)
    h = 1e-6
    dS = (projected(n + h)[0] - projected(n - h)[0]) / (2 * h)
    G = Phi.T @ (w[:, None] * Phi)
    F = core._det_one(x, y, w, m, n, terms)
    print(f"{n:6.2f} {2 * c[-1] * F:14.6e} {np.linalg.det(G) * dS:14.6e} {2 * c[-1] * F / (np.linalg.det(G) * dS):12.8f}")
""")

md(r"""
The ratio is one to the accuracy of the finite difference. A sign change of $F$ from $-$ to $+$ is therefore a minimum of $S_w(n)$.

The identity also locates the **spurious roots**. Where two columns of the design coincide, $\det G = 0$ and $F$ changes sign although $S_w$ has no stationary point there. In members with both a plastic and a power-law term this happens at $n = m$, where $x^n = x^m$, and in members with a constant term at $n = 0$, where $x^n = 1$. The fit skips roots within 0.02 of these points. The figure shows $F(n)$ and $S_w(n)$ for the 5P member at $m = 1/2$ on the foam data: the root at $n = m$ is spurious.
""")

code(r"""
m5, t5 = 0.5, ("1", "m", "n")
y5 = tau ** m5; w5 = 1 / (m5 * y5) ** 2; s5 = np.sqrt(w5)
ns = np.linspace(0.02, 1.5, 900)
F = core._det_grid(x, y5, w5, m5, ns, t5)
def S5(n):
    Phi = core._design(x, m5, n, t5)
    c, *_ = np.linalg.lstsq(Phi * s5[:, None], y5 * s5, rcond=None)
    return float(np.sum(w5 * (y5 - Phi @ c) ** 2))
S = np.array([S5(n) for n in ns])
roots = [float(r) for r in ns[:-1][np.sign(F[:-1]) != np.sign(F[1:])]]

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
env = np.array([np.max(np.abs(F[max(0, k - 45):k + 46])) for k in range(F.size)])
ax[0].plot(ns, F / env, color=COL["5P"])
ax[0].axhline(0, color="0.4", lw=0.8)
ax[0].axvspan(m5 - 0.02, m5 + 0.02, color="0.85", lw=0)
ax[0].set(xlabel="exponent $n$", ylabel="$F(n)$, locally scaled")
ax[1].plot(ns, S / S.min(), color=COL["5P"])
ax[1].axvspan(m5 - 0.02, m5 + 0.02, color="0.85", lw=0)
ax[1].set(xlabel="exponent $n$", ylabel="$S_w(n)/S_{w,\\min}$")
for a, l in zip(ax, "ab"):
    a.text(0.02, 0.95, f"({l})", transform=a.transAxes, va="top")
fig.tight_layout(); plt.show()
print("sign changes of F near n =", [round(r, 3) for r in roots])
print("minimum of S_w at n =", round(float(ns[np.argmin(S)]), 3), "; the change at n = m = 0.5 is the spurious root (grey band)")
""")

md(r"""
In (a) $F$ is divided by the largest $|F|$ within $\pm0.075$ in $n$, because it spans many orders of magnitude; the sign and the roots are unchanged. The grey band marks $|n - m| < 0.02$.

## 3. One member without starting values

`core.fit_model` fits one member. For each $m$ on a grid of 77 values (or the fixed $m$ of the member), every non-spurious root of $F(n)$ on a 600-point grid is refined by Brent's method; the coefficients follow by linear least squares, are clipped to be non-negative, and each candidate is polished at fixed $m$ on the exact relative residual $\tau_{\rm model}/\tau - 1$. The three lowest minima of the profile $S(m)$ are then polished over all parameters. The only inputs besides the data are the bounds of the search box: $0.1 \le m \le 2$, $0.02 \le n \le 3$ (and $-4 \le m \le -0.1$ for the Carreau–Yasuda branch of T0).

On noise-free data every member returns its parameters to round-off:
""")

code(r"""
g = np.geomspace(0.01, 1000.0, 41)
spec = {s["key"]: s for s in core.MODELS if not (s["key"] == "T0" and s["m_range"][0] < 0)}
for key, p in [("5P", (5.0, 0.10, 1.0, 0.5, 0.20)), ("GC", (5.0, 0.0, 1.5, 0.6, 0.30)),
               ("GB", (5.0, 0.05, 4.0, 1.0, 0.35)), ("HB", (5.0, 0.0, 2.0, 1.0, 0.40))]:
    r = core.fit_model(g, core.tau5p(g, *p), spec[key])
    err = max(abs(r[k] / v - 1) for k, v in zip(core.NAMES, p) if v != 0)
    print(f"{key:<3} tau0 = {r['tau0']:.10f}  m = {r['m']:.10f}  n = {r['n']:.10f}   largest relative error {err:.1e}")
""")

md(r"""
The profile $S(m)$ shows how well the data determine $m$. For the foam, the GC member has a shallow profile with its minimum near the upper bound $m = 2$, while HC has a clear minimum at small $m$:
""")

code(r"""
fig, ax = plt.subplots(figsize=(3.6, 2.8))
fits = {f["model"]: f for f in core.fit_family(gd, tau, keep_edge=True)}
smin = min(f["S"] for f in fits.values())
for k in ("5P", "GC", "HC", "T0"):
    f = fits[k]
    ax.semilogy(f["profile_m"], f["profile_S"] / smin, color=COL[k], ls="--" if core.on_edge(f) else "-",
                label=k + (" (edge fit)" if core.on_edge(f) else ""))
ax.set(xlabel="exponent $m$", ylabel="$S(m)/S_{\\min}$", ylim=(0.9, 30))
ax.legend(loc="upper center", ncol=2)
fig.tight_layout(); plt.show()
""")

md(r"""
## 4. Model selection on a measured foam

The foam data are 152 points from seven acquisition series, digitized from Fig. 3b of Ovarlez, Krishan and Cohen-Addad, EPL 91 (2010) 68005 (plot-derived values; see `data/README.md`). `yf.analyze` fits every member and ranks them by

$$\mathrm{AICc} = N\ln(S/N) + 2k' + \frac{2k'(k'+1)}{N-k'-1}, \qquad k' = k + 1,$$

where $S$ is the sum of squared relative residuals and $k'$ counts the $k$ constitutive parameters and the error variance. Differences below 2 mean about equal support; above 10, no support.
""")

code(r"""
res = yf.analyze(gd, tau)
print(yf.table(res)); print(); print(res["message"])
""")

md(r"""
Herschel–Bulkley is selected with $\tau_0 \approx 30.7$ Pa. GC fits slightly better but pays for its extra parameter; HC is close behind. GB and 5P collapse onto smaller members ($\mu_p = 0$), and T0 sits on the edge $n \to 0$, so it is left out of the ranking (Section 5). The selection is stable: in the paper, leaving out one acquisition series at a time selects HB in all seven folds (`results/foam_example.json`).
""")

code(r"""
fe = json.loads((ROOT / "results" / "foam_example.json").read_text())
print("selected in the leave-one-series-out folds:", fe["cv_selected"])
print("out-of-sample rms error (%):", {k: round(v, 2) for k, v in fe["cv_rms_pct"].items()})
""")

md(r"""
## 5. The edge rule and the flag

When $n \to 0$ the power-law term $K\dot\gamma^n$ is nearly constant over the window and acts as a yield stress; when $n \approx m$ the plastic and power-law terms coincide. A fit on either edge is a smaller member in disguise: in members with a constant term one parameter is not determined, and a T0 fit with $n \to 0$ imitates a yield stress without having one. The edge rule leaves fits with $n < n_{\min} + \varepsilon$ or $|n - m| < \varepsilon$ ($n_{\min} = 0.02$, $\varepsilon = 0.03$) out of the ranking.

The rule decides which member is reported, but it cannot create information that the window does not hold. When the best fit overall is a no-yield T0 fit on the edge $n \to 0$ while the edge rule selects a member with $\tau_0 > 0$, the data cannot tell a yield stress from a weak power law, and `analyze` raises a flag. The negative control of the paper is a fluid without a yield stress, $\tau^{1/2} = (0.1\dot\gamma)^{1/2} + \dot\gamma^{0.03}$, over five decades with 3% noise:
""")

code(r"""
def control(n, lo, decades, noise=0.03, seed=1):
    g = np.geomspace(lo, lo * 10 ** decades, 8 * decades + 1)
    rng = np.random.default_rng(seed)
    return g, core.tau5p(g, 0.0, 0.10, 1.0, 0.5, n) * (1 + noise * rng.standard_normal(g.size))

g, t = control(0.03, 0.01, 5)
r = yf.analyze(g, t)
print(yf.table(r)); print(); print(r["message"])
""")

md(r"""
The two edge fits have negative $\Delta$AICc: they fit better than the selected member, but they are excluded. The flag fires. Because the true exponent $n = 0.03$ lies inside the edge band, the true model is always excluded, and no window within this search box can resolve the question; the flag is the honest answer. Over 20 seeds of this control the flag fires in 15 (paper, Section 3.4).

The flag is not a guarantee. With $n = 0.1$ the true T0 fit is off the edge, and the outcome depends on the window: over three decades a Heinz–Casson member with a spurious yield stress wins without a flag, while five or seven decades recover the fluid without a yield stress.
""")

code(r"""
for lo, D in [(1.0, 3), (0.1, 5), (0.01, 7)]:
    g, t = control(0.1, lo, D)
    r = yf.analyze(g, t)
    close = ", ".join(f"{f['model']} ({f['dAICc']:.1f})" for f in r["close"])
    print(f"{D} decades: selected {r['winner']['model']:<3} tau0 = {r['winner']['tau0']:.3f} Pa   flag {r['flag']!s:<5}  within dAICc < 2: {close}")
""")

md(r"""
A yield stress inferred from a window of three decades should therefore be confirmed by data at lower shear rates, whatever the ranking says.

## 6. Pipe flow

The practical consequence of a choice of model is the flow it predicts. For steady laminar flow in a pipe of radius $R$, the shear stress varies linearly from zero on the axis to $\tau_w$ at the wall, and the Rabinowitsch–Mooney relation gives the apparent wall shear rate

$$\frac{4Q}{\pi R^3} = \frac{4}{\tau_w^3}\int_0^{\tau_w}\tau^2\,\dot\gamma(\tau)\,d\tau ,$$

with $\dot\gamma = 0$ below the yield stress (the plug). `yf.pipe_flow` evaluates the integral along the fitted flow curve. For a Bingham fluid it agrees with the Buckingham–Reiner equation, to within the accuracy of the quadrature (better than 0.05 per cent), $4Q/\pi R^3 = (\tau_w/\mu_p)(1 - \tfrac43\phi + \tfrac13\phi^4)$, $\phi = \tau_0/\tau_w$:
""")

code(r"""
bingham = dict(A=5.0, B=0.2, C=0.0, m=1.0, n=float("nan"))
tw = np.array([6.0, 10.0, 40.0]); phi = 5.0 / tw
print("numerical :", yf.pipe_flow(bingham, tw))
print("analytical:", tw / 0.2 * (1 - 4 / 3 * phi + phi ** 4 / 3))
""")

md(r"""
For the foam, the members within $\Delta\mathrm{AICc} \approx 2$ and the excluded T0 edge fit predict nearly the same pipe flow in the measured range; they differ where the wall stress approaches the yield stress, that is, near the onset of flow, where the fits extrapolate below the lowest measured rate. Panel (b) shows the wall stress each member needs for a given apparent wall shear rate, relative to HB.
""")

code(r"""
tw = np.linspace(26.0, 140.0, 571)
ga = np.geomspace(1e-3, 30.0, 300)
byk = {f["model"]: f for f in res["fits"]}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
pipe = {}
for k in ("HB", "GC", "HC", "T0"):
    pipe[k] = yf.pipe_flow(byk[k], tw)
    ax[0].semilogy(tw, pipe[k], color=COL[k], ls="--" if k == "T0" else "-", label=k + (" (edge fit)" if k == "T0" else ""))
tw_at = {k: np.interp(ga, v, tw) for k, v in pipe.items()}
for k in pipe:
    ax[1].semilogx(ga, 100 * (tw_at[k] / tw_at["HB"] - 1), color=COL[k], ls="--" if k == "T0" else "-")
ax[0].axvspan(26, tau.min(), color="0.9", lw=0)
ax[0].set(xlabel="wall shear stress $\\tau_w$ (Pa)", ylabel="$4Q/\\pi R^3$ (s$^{-1}$)", ylim=(1e-4, 100))
ax[1].axvspan(1e-3, gd.min(), color="0.9", lw=0)
ax[1].set(xlabel="$4Q/\\pi R^3$ (s$^{-1}$)", ylabel="wall stress relative to HB (%)")
ax[0].legend(loc="lower right")
for a, l in zip(ax, "ab"):
    a.text(0.03, 0.95, f"({l})", transform=a.transAxes, va="top")
fig.tight_layout(); plt.show()
print("relative wall stress at 4Q/piR^3 = 0.01 1/s (%):", {k: round(float(np.interp(1e-2, ga, 100 * (tw_at[k] / tw_at['HB'] - 1))), 2) for k in pipe})
mid = (ga >= 0.1) & (ga <= 10)
print("largest |difference| for 0.1-10 1/s (%):", {k: round(float(np.max(np.abs(100 * (tw_at[k] / tw_at['HB'] - 1))[mid])), 2) for k in pipe})
""")

md(r"""
Both panels share the legend of (a); the shaded regions lie below the lowest measured stress (a) or shear rate (b). Within the measured range the members agree to a fraction of a per cent, so for pipe flow there the choice among supported members hardly matters. Near the onset of flow they differ by a few per cent, and the flow rate at a wall stress just above the yield stress differs by a large factor, because each member places the yield stress differently.

## 7. Emulsions with a varying continuous phase

Caggioni, Trappe and Spicer (J. Rheol. 64 (2020) 413–422) measured concentrated oil-in-water emulsions (75 and 85 wt.% oil) at 20, 30 and 40 °C, where the viscosity of the continuous phase falls by a factor of 23. They found that the Herschel–Bulkley exponent changes with temperature and proposed the three-component model $\tau = \sigma_y + \sigma_y(\dot\gamma/\dot\gamma_c)^{1/2} + \eta_{bg}\dot\gamma$, which is the CTS member of the family. The six flow curves of their Fig. 1 (21 rates from 1 to 100 s$^{-1}$, the range they fitted) were digitized for Section 3.8 of the paper (`data/external/caggioni2020_fig1_digitized.csv`; plot-derived values, see `data/README.md`). The next cell fits every member to each curve.
""")

code(r"""
import csv
rows = [r for r in csv.reader(open(ROOT / "data" / "external" / "caggioni2020_fig1_digitized.csv")) if r and not r[0].startswith("#")][1:]
curves = {}
for oil, T, eta, g, s in rows:
    curves.setdefault((int(oil), int(T), float(eta)), []).append((float(g), float(s)))
print(f"{'oil':>4}{'T':>4}{'eta_sol':>8}  {'winner':<6}{'tau0':>6}   {'dAICc HB':>8} {'dAICc CTS':>9}   members within 2")
for (oil, T, eta), v in curves.items():
    g, s = np.array(v).T
    r = yf.analyze(g, s)
    d = {f["model"]: f["dAICc"] for f in r["ranked"]}
    print(f"{oil:>4}{T:>4}{eta:>8.2f}  {r['winner']['model']:<6}{r['winner']['tau0']:>6.2f}   {d['HB']:>8.1f} {d['CTS']:>9.1f}   "
          + ", ".join(f"{f['model']} ({f['tau0']:.1f})" for f in r["close"]) + ("   FLAG" if r["flag"] else ""))
""")

md(r"""
Herschel–Bulkley is selected for one curve (85 wt.%, 20 °C) and is far behind for the other five, in line with the conclusion of Caggioni et al. that the Herschel–Bulkley exponent mixes two regimes. But their CTS member is within $\Delta\mathrm{AICc} < 2$ only for 75 wt.% at 20 °C; members with a free power of the stress (HC, GC, 5P) or the generalized Bingham model fit better. Over two decades the selected member is not robust: in the paper, removing the point at 100 s$^{-1}$ changes it for four of the six curves, and the members within $\Delta\mathrm{AICc} < 2$ report yield stresses that differ by up to about two thirds. For 75 wt.% at 30 °C the selected 5P fit has its exponent $n$ on the upper bound of the search (flag `n at bound`), so it is not an interior optimum. For 85 wt.% at 30 °C the best member has no yield stress at all, with an exponent ($n \approx 0.08$) just above the edge cutoff, so the flag stays silent. Two decades of shear rate are not enough to fix either the member or the yield stress, as Section 3.6 of the paper found for synthetic data. The full analysis, with 100 noisy copies of each curve, is `scripts/emulsion_example.py`; Fig. 9 is drawn by `scripts/fig_emulsion.py`.

## 8. Reproducing the numbers of the paper

Every number quoted in the paper is either generated from the archived results into LaTeX macros (`scripts/export_numbers.py`) or checked by `scripts/verify_numbers.py`, which compares each value stated in words with the data, rounded values to half a unit in their last printed digit and bounds one-sidedly:
""")

code(r"""
out = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_numbers.py")], capture_output=True, text=True, cwd=ROOT)
print("\n".join(out.stdout.strip().splitlines()[-6:]))
""")

md(r"""
## Exercises

1. Generate Herschel–Bulkley data ($\tau_0 = 5$ Pa, $K = 2$ Pa s$^n$, $n = 0.4$) over two, three and four decades with 2% noise. From which window width on is HB selected in most of 20 seeds, and how large is the error of $\tau_0$ when it is not?
2. Repeat the control of Section 5 with $n = 0.06$. Is the true exponent inside the edge band? How often does the flag fire over 20 seeds?
3. Fit the foam data with the edge rule switched off (`core.fit_family(gd, tau, keep_edge=True)` and rank all fits by AICc). Which member wins, and what yield stress does it imply?
4. For the 5P member, plot $F(n)$ at several values of $m$ and follow the spurious root at $n = m$ and the true roots as $m$ changes.
5. Use `yf.pipe_flow` to find, for each supported foam member, the wall stress at which $4Q/\pi R^3 = 0.01$ s$^{-1}$, and relate the differences to the fitted yield stresses.
6. Open `web/yield_stress_family_fit.html`, paste the foam data, and compare its table with Section 4.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}})
out = Path(__file__).resolve().parent / "tutorial_yield_stress_family.ipynb"
nbf.write(nb, out)
print("written", out)
