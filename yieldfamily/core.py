"""Core of yieldfamily: fit the five-parameter (5P) yield-stress model and its 4P and 3P
special cases without starting values, and rank them by AICc.

    5P:  tau^m = tau0^m + (mu_p * gdot)^m + K * gdot^n

Special cases
-------------------------------------------
4P  GC    generalized Casson        mu_p = 0
    GB    generalized Bingham       m = 1
    T0    tau0 = 0                  no yield stress; for m < 0 this is the
                                    Carreau-Yasuda model with eta_inf = 0
3P  HC    Heinz-Casson              m = n  (one rate term (mu_p gdot)^m)
    HB    Herschel-Bulkley          m = 1, mu_p = 0
    MB    modified Bingham          m = 1, n = 2
    CTS   Caggioni et al. (2020)    m = 1, n = 1/2

Carreau-Yasuda with eta_inf = 0, eta = eta0 [1 + (lambda gdot)^a]^((n_cy-1)/a),
is tau^m = (eta0 gdot)^m + eta0^m lambda^a gdot^(m+a) with m = a/(n_cy - 1) < 0,
so it is the T0 member with negative m.  The script fits both signs of m for
T0 and keeps the better one.

Method
------
Every member is linear in its coefficients A = tau0^m, B = mu_p^m, C = K once
written for y = tau^m.  Weights w = 1/(m y)^2 make the weighted residual equal
to the relative stress residual to first order.  Where n is free, the normal
equations and dS/dn = 0 form one homogeneous system, so the optimal n is a root
of the consistency determinant

    F(n) = det [[G(n), -a(n)], [p(n)^T, -p_sigma(n)]] = 0,

G = Phi^T W Phi, a = Phi^T W y, p = Phi^T W psi, p_sigma = psi^T W y,
psi = gdot^n ln gdot.  Spurious roots where gdot^n coincides with another basis
function (n = 0 next to the constant, n = m next to gdot^m) are excluded.
Every root is polished at fixed m on the exact relative stress residual,
giving a profile S(m) over a grid of m; a bounded trust-region polish over all
free parameters, from the lowest minima of the profile, finishes the fit.
Coefficients are kept non-negative.  AICc = N ln(S/N) + 2k' + 2k'(k'+1)/(N-k'-1), k' = k + 1,
with S the sum of squared relative residuals, k the number of model parameters
and the extra 1 for the estimated error variance.
A fit whose free exponent sits on a degenerate edge (n -> 0, where K gdot^n
acts as a yield stress, or n ~ m, where the mu_p and K terms coincide) is a
smaller member in disguise: in members with a constant term a parameter is not
determined, and a tau0 = 0 fit with n -> 0 imitates a yield stress.  It is
shown but left out of the AICc ranking unless --keep-edge is given
(yieldfamily.analyze reports both rankings and the ambiguity flag).

Study commands, from the repository root (fivep_fit.py calls this module)
---------------------------------------------------------------------------
    python fivep_fit.py demo                 # 5P, exact data, 4 test models
    python fivep_fit.py multistart           # 5P, noisy data vs random starts
    python fivep_fit.py select               # which model AICc picks, synthetic data
    python fivep_fit.py fit mydata.csv       # all models on your flow curve
    python fivep_fit.py window               # selection vs window width and noise

Options: multistart [--seeds 5] [--starts 200] [--noise 0.03];
select [--seeds 5] [--noise 0.03] [--keep-edge]; fit [--keep-edge]; window [--truth 5P|5P-sep|GB|HB|HC|CY]
[--decades 3,4,5,6,7,8] [--noises 0.005,0.01,0.02,0.03,0.05] [--seeds 10]
[--ppd 8] [--keep-edge].  A data file has two columns: shear rate
(1/s) and shear stress (Pa); a header line is allowed.  Results go to
./results/.  Needs Python 3.9+, numpy and scipy.
"""
import argparse
import csv
import math
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"      # results/ of the repository
NAMES = ("tau0", "mu_p", "K", "m", "n")

# Search box, shared by our fits and the random-start comparison.
M_LO, M_HI = 0.1, 2.0          # positive branch of m
M_NEG = (-4.0, -0.1)           # negative branch of m (T0 only, i.e. CY)
N_LO, N_HI = 0.02, 3.0
A_LO, A_HI = 0.02, 5.0         # CY branch: n = m + a
EDGE = 0.03                    # distance that counts as "on a degenerate edge"


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
# terms: which of the basis functions 1, gdot^m, gdot^n the member uses
# m, n : fixed value, or None for a free parameter
# n_from_m: n = m + a with a in (A_LO, A_HI)  (CY branch)
MODELS = [
    dict(key="5P",  label="5P",                        k=5, terms=("1", "m", "n"),
         m=None, n=None, m_range=(M_LO, M_HI)),
    dict(key="GC",  label="generalized Casson",        k=4, terms=("1", "n"),
         m=None, n=None, m_range=(M_LO, M_HI)),
    dict(key="GB",  label="generalized Bingham",       k=4, terms=("1", "m", "n"),
         m=1.0, n=None),
    dict(key="T0",  label="tau0 = 0",                  k=4, terms=("m", "n"),
         m=None, n=None, m_range=(M_LO, M_HI)),
    dict(key="T0",  label="tau0 = 0 (CY, eta_inf = 0)", k=4, terms=("m", "n"),
         m=None, n=None, m_range=M_NEG, n_from_m=True),
    dict(key="HC",  label="Heinz-Casson",              k=3, terms=("1", "m"),
         m=None, m_range=(M_LO, M_HI)),
    dict(key="HB",  label="Herschel-Bulkley",          k=3, terms=("1", "n"),
         m=1.0, n=None),
    dict(key="MB",  label="modified Bingham",          k=3, terms=("1", "m", "n"),
         m=1.0, n=2.0),
    dict(key="CTS", label="Caggioni et al. 2020",      k=3, terms=("1", "m", "n"),
         m=1.0, n=0.5),
]
SPEC_5P = MODELS[0]


def tau5p(gd, tau0, mup, K, m, n):
    """Shear stress of the 5P model."""
    return (tau0**m + (mup * gd)**m + K * gd**n) ** (1.0 / m)


def tau_cy0(gd, eta0, lam, a, n_cy):
    """Carreau-Yasuda shear stress with eta_inf = 0."""
    return eta0 * gd * (1.0 + (lam * gd) ** a) ** ((n_cy - 1.0) / a)


def make_data(truth, gd, noise, rng):
    """5P stress with multiplicative Gaussian noise of relative size `noise`."""
    return tau5p(gd, *truth) * (1.0 + noise * rng.standard_normal(gd.size))


# --------------------------------------------------------------------------
# generic machinery
# --------------------------------------------------------------------------
def _design(X, m, n, terms):
    cols = []
    for t in terms:
        cols.append(np.ones_like(X) if t == "1" else X**m if t == "m" else X**n)
    return np.column_stack(cols)


def _det_grid(X, y, w, m, ns, terms):
    """Consistency determinant F(n) for every n of the array ns."""
    G, N, k = ns.size, X.size, len(terms)
    Xn = X[None, :] ** ns[:, None]
    cols = []
    for t in terms:
        if t == "1":
            cols.append(np.ones((G, N)))
        elif t == "m":
            cols.append(np.broadcast_to(X**m, (G, N)))
        else:
            cols.append(Xn)
    Phi = np.stack(cols, axis=2)                       # G x N x k
    psi = Xn * np.log(X)[None, :]
    WPhi = w[None, :, None] * Phi
    M = np.empty((G, k + 1, k + 1))
    M[:, :k, :k] = np.einsum("gni,gnj->gij", Phi, WPhi)
    M[:, :k, k] = -np.einsum("gni,n->gi", WPhi, y)
    M[:, k, :k] = np.einsum("gni,gn->gi", WPhi, psi)
    M[:, k, k] = -psi @ (w * y)
    return np.linalg.det(M)


def _det_one(X, y, w, m, n, terms):
    return float(_det_grid(X, y, w, m, np.array([n]), terms)[0])


def _n_roots(X, y, w, m, spec, ngrid=600, margin=0.02):
    """Roots of F(n), spurious ones excluded."""
    terms = spec["terms"]
    if spec.get("n_from_m"):
        ns = np.linspace(m + A_LO, m + A_HI, ngrid)
    else:
        ns = np.linspace(N_LO, N_HI, ngrid)
    keep = np.ones(ngrid, bool)
    if "m" in terms:
        keep &= np.abs(ns - m) > margin
    if "1" in terms:
        keep &= np.abs(ns) > margin
    F = _det_grid(X, y, w, m, ns, terms)
    roots = []
    for i in range(ngrid - 1):
        if keep[i] and keep[i + 1] and F[i] * F[i + 1] < 0.0:
            # The grid and the single evaluation can disagree in sign when F is
            # at round-off level everywhere (data fitted exactly with C = 0,
            # so that F vanishes for every n); such brackets carry no root.
            try:
                roots.append(brentq(lambda n: _det_one(X, y, w, m, n, terms),
                                    ns[i], ns[i + 1], xtol=1e-14))
            except ValueError:
                pass
    return roots


def _layout(spec):
    """Bounds of the free parameters: coefficients, then m, then n (or a)."""
    k = len(spec["terms"])
    lo, hi = [0.0] * k, [np.inf] * k
    free_m = spec["m"] is None
    free_n = "n" in spec["terms"] and spec.get("n") is None
    if free_m:
        lo.append(spec["m_range"][0])
        hi.append(spec["m_range"][1])
    if free_n:
        r = (A_LO, A_HI) if spec.get("n_from_m") else (N_LO, N_HI)
        lo.append(r[0])
        hi.append(r[1])
    return free_m, free_n, np.array(lo), np.array(hi)


def _unpack(p, spec, m_fixed=None):
    k = len(spec["terms"])
    c, i = p[:k], k
    if spec["m"] is not None:
        m = spec["m"]
    elif m_fixed is not None:
        m = m_fixed
    else:
        m, i = p[i], i + 1
    if "n" not in spec["terms"]:
        n = m if spec["key"] == "HC" else None
    elif spec.get("n") is not None:
        n = spec["n"]
    else:
        n = m + p[i] if spec.get("n_from_m") else p[i]
    return c, m, n


def _resid(p, spec, X, tau, m_fixed=None):
    """Exact relative stress residual tau_model/tau - 1."""
    c, m, n = _unpack(p, spec, m_fixed)
    with np.errstate(all="ignore"):
        base = _design(X, m, n, spec["terms"]) @ c
        if abs(m) < 1e-8 or not np.all(np.isfinite(base)) or np.any(base <= 0.0):
            return np.full_like(tau, 1e3)
        r = base ** (1.0 / m) / tau - 1.0
    return np.where(np.isfinite(r), r, 1e3)


def _candidates_at_m(X, tau, spec, m):
    """Start-free candidates at fixed m, each polished at that m."""
    y = tau**m
    w = 1.0 / (m * y) ** 2
    sw = np.sqrt(w)
    free_m, free_n, lo, hi = _layout(spec)
    k = len(spec["terms"])
    ns = _n_roots(X, y, w, m, spec) if free_n else [spec.get("n")]
    lo_m = np.delete(lo, k) if free_m else lo      # m is held fixed here
    hi_m = np.delete(hi, k) if free_m else hi
    out = []
    for n in ns:
        Phi = _design(X, m, m if n is None else n, spec["terms"])
        c, *_ = np.linalg.lstsq(Phi * sw[:, None], y * sw, rcond=None)
        q0 = list(np.maximum(c, 0.0))
        if free_n:
            q0.append(n - m if spec.get("n_from_m") else n)
        q0 = np.clip(np.array(q0, float), lo_m, hi_m)
        s = least_squares(_resid, q0, args=(spec, X, tau, m if free_m else None),
                          bounds=(lo_m, hi_m), method="trf", x_scale="jac",
                          max_nfev=300)
        out.append((float(np.sum(s.fun ** 2)), s.x))
    return out


def fit_model(gd, tau, spec, n_m=77):
    """Fit one member of the family with no starting values.  Returns a dict."""
    gd = np.asarray(gd, float)
    tau = np.asarray(tau, float)
    t_scale = math.sqrt(float(tau.min()) * float(tau.max()))
    if 1e-12 <= t_scale <= 1e12 or not math.isfinite(t_scale) or t_scale <= 0.0:
        t_scale = 1.0
    else:
        tau = tau / t_scale
    x0 = math.sqrt(gd.min() * gd.max())     # scale rates for conditioning
    X = gd / x0
    free_m, free_n, lo, hi = _layout(spec)
    k = len(spec["terms"])

    if free_m:
        m_grid = np.linspace(spec["m_range"][0], spec["m_range"][1], n_m)
    else:
        m_grid = np.array([spec["m"]])
    prof = np.full(m_grid.size, np.inf)
    cand = [None] * m_grid.size
    for j, m in enumerate(m_grid):
        for S, q in _candidates_at_m(X, tau, spec, m):
            if S < prof[j]:
                prof[j], cand[j] = S, q
    if not np.any(np.isfinite(prof)) or np.min(prof) >= 1e3 * tau.size:
        return None

    if free_m:
        idx = [j for j in range(m_grid.size) if np.isfinite(prof[j])
               and (j == 0 or prof[j] <= prof[j - 1])
               and (j == m_grid.size - 1 or prof[j] <= prof[j + 1])]
        idx = sorted(idx, key=lambda j: prof[j])[:3]
        best = None
        for j in idx:
            q = cand[j]
            p0 = np.concatenate([q[:k], [m_grid[j]], q[k:]])
            sol = least_squares(_resid, p0, args=(spec, X, tau), bounds=(lo, hi),
                                method="trf", x_scale="jac", xtol=1e-15,
                                ftol=1e-15, gtol=1e-15, max_nfev=5000)
            S = float(np.sum(sol.fun ** 2))
            if best is None or S < best[0]:
                best = (S, sol.x)
        S, p = best
    else:
        j = int(np.argmin(prof))
        sol = least_squares(_resid, cand[j], args=(spec, X, tau), bounds=(lo, hi),
                            method="trf", x_scale="jac", xtol=1e-15,
                            ftol=1e-15, gtol=1e-15, max_nfev=5000)
        S, p = float(np.sum(sol.fun ** 2)), sol.x

    out = _natural(p, spec, x0, S, gd.size, m_grid, prof)
    if t_scale != 1.0 and out is not None:
        sm = t_scale ** out["m"]
        out["tau0"] *= t_scale
        out["mu_p"] *= t_scale
        out["K"] *= sm
        out["A"] *= sm
        out["B"] *= sm
        out["C"] *= sm
        if "eta0" in out:
            out["eta0"] = out["mu_p"]
    return out


def aicc_score(S, N, k):
    """AICc for least squares of relative residuals with the error variance estimated.

    k counts the constitutive parameters; the estimated error variance adds one
    more parameter, so the penalty uses k + 1 (the usual convention).
    """
    kk = k + 1
    return N * math.log(max(S / N, 1e-28)) + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)


def _natural(p, spec, x0, S, N, m_grid, prof):
    """Convert scaled coefficients to tau0, mu_p, K (and CY parameters)."""
    c, m, n = _unpack(p, spec)
    coef = dict(zip(spec["terms"], c))
    A = coef.get("1", 0.0)
    B = coef.get("m", 0.0) * x0 ** (-m)
    C = coef.get("n", 0.0) * x0 ** (-n) if "n" in spec["terms"] else 0.0
    with np.errstate(all="ignore"):
        tau0 = A ** (1.0 / m) if A > 0 else 0.0
        mup = B ** (1.0 / m) if B > 0 else 0.0
    tau0 = tau0 if math.isfinite(tau0) else float("nan")
    mup = mup if math.isfinite(mup) else float("nan")
    k = spec["k"]
    aicc = aicc_score(S, N, k)
    big = max(abs(v) for v in c) or 1.0
    zero_flags = [f"{name}=0" for t, name in (("1", "tau0"), ("m", "mu_p"), ("n", "K"))
                  if t in coef and coef[t] <= 1e-9 * big]
    has_k = "K=0" not in zero_flags
    flags = []
    free_n = "n" in spec["terms"] and spec.get("n") is None
    if free_n and has_k and not spec.get("n_from_m") and n < N_LO + EDGE:
        flags.append("n->0")        # K gdot^n is nearly constant: acts as a yield stress
    if free_n and has_k and "m" in spec["terms"] and abs(n - m) < EDGE:
        flags.append("n~m")
    flags.extend(zero_flags)
    if "tau0=0" in zero_flags:
        tau0 = 0.0                  # the solver leaves a residue of order 1e-40
    if "mu_p=0" in zero_flags:
        mup = 0.0
    if not has_k:
        C = 0.0                     # same treatment as tau0 and mu_p
    if spec["m"] is None and min(abs(m - spec["m_range"][0]),
                                 abs(m - spec["m_range"][1])) < 1e-6:
        flags.append("m at bound")
    if free_n and has_k and not spec.get("n_from_m") and abs(n - N_HI) < 1e-6:
        flags.append("n at bound")  # the exponent stopped at the upper end of the search
    out = dict(model=spec["key"], label=spec["label"], k=k, N=N, S=S,
               rms=math.sqrt(S / N), AICc=aicc, tau0=tau0, mu_p=mup, K=C,
               m=m, n=n if n is not None else float("nan"),
               A=A, B=B, C=C, flags=" ".join(flags),
               profile_m=m_grid, profile_S=prof)
    if m < 0 and B > 0 and C > 0 and "mu_p=0" not in flags and "K=0" not in flags:
        a = n - m
        out.update(eta0=mup, lam=(C / B) ** (1.0 / a), a=a, n_cy=1.0 + a / m)
    if m < 0 and C > 0 and "K=0" not in flags and (n / m) < 0:
        out["flags"] = " ".join(flags + ["non-monotone"])
    return out


def on_edge(r):
    """A fit whose free exponent sits on a degenerate edge (n -> 0 or n ~ m)."""
    return ("n->0" in r["flags"]) or ("n~m" in r["flags"])


def fit_family(gd, tau, keep_edge=False):
    """Fit every member; for T0 keep the better sign of m.

    Fits on a degenerate edge (n -> 0, or n ~ m) are smaller members in
    disguise: in members with a constant term a parameter is not determined,
    and a tau0 = 0 fit with n -> 0 imitates a yield stress.  By default they are
    left out of the AICc ranking (they are still returned,
    after the ranked models, with excluded = True and weight nan).  With
    keep_edge=True every fit is ranked.  If every fit is on an edge, all are
    ranked.
    """
    best = {}
    for spec in MODELS:
        r = fit_model(gd, tau, spec)
        if r is not None and (spec["key"] not in best
                              or r["S"] < best[spec["key"]]["S"]):
            best[spec["key"]] = r
    fits = list(best.values())
    for r in fits:
        r["excluded"] = (not keep_edge) and on_edge(r)
    if all(r["excluded"] for r in fits):
        for r in fits:
            r["excluded"] = False
    ranked = sorted([r for r in fits if not r["excluded"]], key=lambda r: r["AICc"])
    others = sorted([r for r in fits if r["excluded"]], key=lambda r: r["AICc"])
    amin = ranked[0]["AICc"]
    wsum = sum(math.exp(-0.5 * (r["AICc"] - amin)) for r in ranked)
    for r in ranked + others:
        r["dAICc"] = r["AICc"] - amin
        r["weight"] = (math.exp(-0.5 * r["dAICc"]) / wsum if not r["excluded"]
                       else float("nan"))
    return ranked + others


def fit_5p(gd, tau):
    return fit_model(gd, tau, SPEC_5P)


# --------------------------------------------------------------------------
# multistart comparison (5P)
# --------------------------------------------------------------------------
def multistart(gd, tau, n_starts, rng):
    """Bounded trust-region 5P fits from random starts, same objective and box."""
    lb = np.array([0.0, 0.0, 0.0, M_LO, N_LO])
    ub = np.array([1e4, 1e3, 1e4, M_HI, N_HI])

    def resid(p):
        with np.errstate(all="ignore"):
            r = tau5p(gd, *p) / tau - 1.0
        return np.where(np.isfinite(r), r, 1e6)

    S_all, best = [], None
    for _ in range(n_starts):
        p0 = np.array([10 ** rng.uniform(-2, 3), 10 ** rng.uniform(-4, 2),
                       10 ** rng.uniform(-3, 3), rng.uniform(M_LO, M_HI),
                       rng.uniform(0.05, 2.0)])
        try:
            s = least_squares(resid, p0, bounds=(lb, ub), method="trf",
                              max_nfev=2000)
            S = float(np.sum(s.fun ** 2))
        except Exception:
            S, s = float("inf"), None
        S_all.append(S)
        if s is not None and (best is None or S < best[0]):
            best = (S, s.x)
    return np.array(S_all), best[1]


def on_degenerate_edge(m, n, tol=EDGE):
    """True where mu_p and K, or tau0 and K, cannot be told apart."""
    return (n < N_LO + tol) or abs(n - m) < tol


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
TRUTHS = {
    "GB (m = 1)":          (5.0, 0.05, 4.0, 1.0, 0.35),
    "5P, m = 0.5":         (5.0, 0.10, 1.0, 0.5, 0.20),
    "5P, m = 0.7":         (10.0, 0.20, 2.0, 0.7, 0.30),
    "5P, n > m (thick.)":  (5.0, 0.50, 0.2, 0.5, 0.90),
}

# Synthetic truths for the model-selection studies.
# name: (label, true model key, true (tau0, m, n), stress function, centre rate)
# The centre rate is near the crossovers of the model's terms; the `window`
# study centres its shear-rate windows there.
TRUTH_LIB = {
    "5P":     ("5P (m = 0.5)", "5P", (5.0, 0.5, 0.2),
               lambda g: tau5p(g, 5.0, 0.10, 1.0, 0.5, 0.20), 50.0),
    "5P-sep": ("5P, separated crossovers", "5P", (5.0, 0.5, 0.2),
               lambda g: tau5p(g, 5.0, 0.01, 1.0, 0.5, 0.20), 400.0),
    "GB":     ("GB", "GB", (5.0, 1.0, 0.35),
               lambda g: tau5p(g, 5.0, 0.05, 4.0, 1.0, 0.35), 50.0),
    "HB":     ("HB", "HB", (5.0, 1.0, 0.40),
               lambda g: tau5p(g, 5.0, 0.0, 2.0, 1.0, 0.40), 10.0),
    "HC":     ("Heinz-Casson", "HC", (5.0, 0.5, 0.5),
               lambda g: tau5p(g, 5.0, 0.10, 0.0, 0.5, 0.50), 50.0),
    "CY":     ("CY (eta_inf = 0)", "T0", (0.0, float("nan"), float("nan")),
               lambda g: tau_cy0(g, 100.0, 1.0, 2.0, 0.3), 1.0),
    # small true n, to test the edge rule where a real exponent is near 0
    "GB-n0.1": ("GB, n = 0.1", "GB", (5.0, 1.0, 0.1),
                lambda g: tau5p(g, 5.0, 0.05, 4.0, 1.0, 0.10), 30.0),
    "HB-n0.1": ("HB, n = 0.1", "HB", (5.0, 1.0, 0.1),
                lambda g: tau5p(g, 5.0, 0.0, 4.0, 1.0, 0.10), 10.0),
}
SELECT_TRUTHS = {TRUTH_LIB[k][0]: (TRUTH_LIB[k][1], TRUTH_LIB[k][3])
                 for k in ("5P", "GB", "HB", "HC", "CY")}


def cmd_demo(args):
    gd = np.geomspace(0.01, 1000.0, 41)
    print("5P model, exact (noise-free) data, 41 rates from 0.01 to 1000 1/s\n")
    print(f"{'case':<22}{'max rel. error':>16}{'S':>12}{'time (s)':>10}")
    for name, truth in TRUTHS.items():
        tau = tau5p(gd, *truth)
        t0 = time.perf_counter()
        r = fit_5p(gd, tau)
        dt = time.perf_counter() - t0
        err = max(abs(r[k] / v - 1.0) for k, v in zip(NAMES, truth))
        print(f"{name:<22}{err:16.1e}{r['S']:12.1e}{dt:10.1f}")
    print("\nmax rel. error = largest |fitted/true - 1| over the five parameters")


def cmd_multistart(args):
    RESULTS.mkdir(exist_ok=True)
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    print(f"5P model, {args.noise:.0%} noise, {args.seeds} data sets per model, "
          f"{args.starts} random starts each\n")
    cases = list(TRUTHS.items())
    if args.case is not None:
        cases = [cases[args.case]]
    for name, truth in cases:
        t0 = time.perf_counter()
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            tau = make_data(truth, gd, args.noise, rng)
            r = fit_5p(gd, tau)
            S_ms, p_ms = multistart(gd, tau, args.starts,
                                    np.random.default_rng(1000 + seed))
            hits = int(np.sum(S_ms <= r["S"] * (1 + 1e-6) + 1e-14))
            lower = bool(np.min(S_ms) < r["S"] * (1 - 1e-6))
            rows.append(dict(case=name, seed=seed, S_ours=r["S"],
                             S_multistart_min=float(np.min(S_ms)),
                             starts=args.starts, starts_reaching_ours=hits,
                             multistart_lower=lower,
                             multistart_best_on_degenerate_edge=bool(
                                 on_degenerate_edge(p_ms[3], p_ms[4])),
                             **{f"{k}_fit": r[k] for k in NAMES},
                             **{f"{k}_multistart": v for k, v in zip(NAMES, p_ms)},
                             **{f"{k}_true": v for k, v in zip(NAMES, truth)}))
        sub = [x for x in rows if x["case"] == name]
        frac = [x["starts_reaching_ours"] / x["starts"] for x in sub]
        low = [x for x in sub if x["multistart_lower"]]
        edge = sum(x["multistart_best_on_degenerate_edge"] for x in low)
        print(f"{name:<20} lower S by multistart: {len(low)}/{len(sub)}"
              f" (on a degenerate edge: {edge});"
              f"  starts reaching our S: mean {np.mean(frac):.0%},"
              f" min {np.min(frac):.0%}   ({time.perf_counter() - t0:.0f} s)")
    out = Path(args.out) if args.out else RESULTS / "fivep_multistart_check.csv"
    _write_csv(out, rows)
    print("\nDegenerate edge: n near 0 (K gdot^n acts as a yield stress) or n near m\n"
          "(mu_p and K terms coincide); there the parameters are not identifiable.")
    print(f"written: {out}")


def _print_family(res):
    print(f"{'model':<28}{'k':>2}{'rms':>8}{'dAICc':>8}{'weight':>8}"
          f"{'tau0':>9}{'mu_p':>10}{'K':>10}{'m':>8}{'n':>8}  flags")
    for r in res:
        w = "  excl." if r["excluded"] else f"{r['weight']:8.2f}"
        print(f"{r['label']:<28}{r['k']:>2}{r['rms']:8.2%}{r['dAICc']:8.1f}"
              f"{w:>8}{r['tau0']:9.3g}{r['mu_p']:10.3g}{r['K']:10.3g}"
              f"{r['m']:8.3f}{r['n']:8.3f}  {r['flags']}")
        if "eta0" in r:
            print(f"{'':<30}as CY: eta0 = {r['eta0']:.4g} Pa s, "
                  f"lambda = {r['lam']:.4g} s, a = {r['a']:.3f}, n = {r['n_cy']:.3f}")


def cmd_fit(args):
    if not Path(args.datafile).is_file():
        raise SystemExit(f"file not found: {args.datafile}")
    gd, tau = _read_two_columns(args.datafile)
    if gd.size < 8 or np.any(gd <= 0) or np.any(tau <= 0):
        raise SystemExit("need at least 8 points with positive rates and stresses")
    print(f"{gd.size} points, shear rate {gd.min():.3g} to {gd.max():.3g} 1/s\n")
    res = fit_family(gd, tau, keep_edge=args.keep_edge)
    _print_family(res)
    print("\nrms: relative stress residual.  dAICc < 2: about as good as the best;"
          "\ndAICc > 10: no support.  Flags: n->0, K gdot^n is nearly constant and"
          "\nacts as a yield stress; n~m, the mu_p and K terms coincide; X=0, that"
          "\ncoefficient vanished (the model reduces to a smaller one)."
          "\nexcl.: on a degenerate edge, left out of the ranking (--keep-edge ranks it).")
    if res[0]["rms"] > 0.10:
        print(f"\nnote: even the best model leaves {res[0]['rms']:.0%} rms residual. If that is"
              "\nwell above the measurement scatter, no member of this family describes"
              "\nthe curve (for example, a yield stress followed by a Newtonian region"
              "\nand then shear thinning, as in a yield-stress Carreau-Yasuda fluid).")
    RESULTS.mkdir(exist_ok=True)
    stem = Path(args.datafile).stem
    keys = ["model", "label", "k", "N", "S", "rms", "AICc", "dAICc", "weight",
            "excluded", "tau0", "mu_p", "K", "m", "n", "flags"]
    out = RESULTS / f"family_{stem}.csv"
    _write_csv(out, [{k: r[k] for k in keys} for r in res])
    five = next((r for r in res if r["model"] == "5P"), None)
    if five is not None:
        np.savetxt(RESULTS / f"fivep_profile_{stem}.csv",
                   np.column_stack([five["profile_m"], five["profile_S"]]),
                   delimiter=",", header="m,S_min_over_n", comments="")
    print(f"written: {out}")


def cmd_select(args):
    RESULTS.mkdir(exist_ok=True)
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    print(f"Model selection by AICc: {args.noise:.0%} noise, {args.seeds} data sets"
          " per true model, 41 rates from 0.01 to 1000 1/s\n")
    print(f"{'true model':<18}{'true key':<10}{'picked by AICc (count)':<34}"
          f"{'winner on edge':>14}{'true within dAICc<2':>21}")
    truths = SELECT_TRUTHS
    if args.only:
        truths = {TRUTH_LIB[k][0]: (TRUTH_LIB[k][1], TRUTH_LIB[k][3])
                  for k in args.only.split(",")}
    for name, (true_key, fun) in truths.items():
        t0 = time.perf_counter()
        picks, close, flagged = {}, 0, 0
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            tau = fun(gd) * (1.0 + args.noise * rng.standard_normal(gd.size))
            res = fit_family(gd, tau, keep_edge=args.keep_edge)
            win = res[0]["model"]
            picks[win] = picks.get(win, 0) + 1
            flagged += ("n->0" in res[0]["flags"]) or ("n~m" in res[0]["flags"])
            d_true = next((r["dAICc"] for r in res if r["model"] == true_key
                           and not r["excluded"]), np.inf)
            close += d_true < 2.0
            for r in res:
                rows.append(dict(true_model=name, seed=seed, model=r["model"],
                                 dAICc=r["dAICc"], weight=r["weight"],
                                 excluded=r["excluded"], rms=r["rms"],
                                 tau0=r["tau0"], mu_p=r["mu_p"], K=r["K"],
                                 m=r["m"], n=r["n"], flags=r["flags"]))
        txt = ", ".join(f"{k} {v}" for k, v in sorted(picks.items(), key=lambda x: -x[1]))
        print(f"{name:<18}{true_key:<10}{txt:<34}{flagged:>4}/{args.seeds}"
              f"{close:>14}/{args.seeds}   ({time.perf_counter() - t0:.0f} s)")
    out = Path(args.out) if args.out else RESULTS / "model_selection.csv"
    _write_csv(out, rows)
    print("\nKeys: " + ", ".join(f"{s['key']} = {s['label']}" for s in MODELS
                                 if not s.get("n_from_m")))
    print(f"written: {out}")


def cmd_window(args):
    """AICc model selection over shear-rate window width and noise level."""
    label, true_key, (tau0_t, m_t, n_t), fun, centre = TRUTH_LIB[args.truth]
    decades = [float(x) for x in args.decades.split(",")]
    noises = [float(x) for x in args.noises.split(",")]
    RESULTS.mkdir(exist_ok=True)
    rows = []
    print(f"Window study, true model: {label}; windows centred on {centre:g} 1/s,"
          f" {args.ppd} points per decade, {args.seeds} data sets per cell\n")
    rule = "edge fits ranked" if args.keep_edge else "edge fits excluded from ranking"
    print(f"({rule})")
    print(f"{'decades':>8}{'noise':>7}{'true picked':>13}{'true dAICc<2':>14}"
          f"{'winner on edge':>16}{'|tau0 err| winner':>19}{'|tau0 err| 5P':>15}"
          f"   most picked")
    t_all = time.perf_counter()
    for D in decades:
        npts = int(round(args.ppd * D)) + 1
        gd = np.geomspace(centre * 10 ** (-D / 2), centre * 10 ** (D / 2), npts)
        for s in noises:
            cell = []
            for seed in range(args.seeds):
                rng = np.random.default_rng([seed, int(round(10 * D)),
                                             int(round(1e4 * s))])
                tau = fun(gd) * (1.0 + s * rng.standard_normal(gd.size))
                res = fit_family(gd, tau, keep_edge=args.keep_edge)
                win = res[0]
                tru = next(r for r in res if r["model"] == true_key)
                five = next(r for r in res if r["model"] == "5P")
                row = dict(truth=args.truth, decades=D, noise=s, seed=seed,
                           points=npts, gd_min=gd[0], gd_max=gd[-1],
                           winner=win["model"], winner_flags=win["flags"],
                           winner_on_edge=("n->0" in win["flags"]) or ("n~m" in win["flags"]),
                           true_picked=win["model"] == true_key,
                           true_dAICc=np.inf if tru["excluded"] else tru["dAICc"],
                           true_excluded=tru["excluded"],
                           tau0_winner=win["tau0"], tau0_truemodel=tru["tau0"],
                           tau0_5p=five["tau0"], m_5p=five["m"], n_5p=five["n"],
                           flags_5p=five["flags"],
                           m_truemodel=tru["m"], n_truemodel=tru["n"],
                           tau0_true=tau0_t, m_true=m_t, n_true=n_t)
                cell.append(row)
            rows += cell
            k = len(cell)
            picked = sum(r["true_picked"] for r in cell)
            close = sum(r["true_dAICc"] < 2.0 for r in cell)
            edge = sum(r["winner_on_edge"] for r in cell)
            if tau0_t > 0:
                err = np.median([abs(r["tau0_winner"] / tau0_t - 1.0) for r in cell])
                err5 = np.median([abs(r["tau0_5p"] / tau0_t - 1.0) for r in cell])
                err_txt = f"{err:>19.1%}{err5:>15.1%}"
            else:
                err_txt = f"{'-':>19}{'-':>15}"
            counts = {}
            for r in cell:
                counts[r["winner"]] = counts.get(r["winner"], 0) + 1
            top = max(counts, key=counts.get)
            print(f"{D:8g}{s:7.1%}{picked:>9}/{k:<3}{close:>10}/{k:<3}{edge:>12}/{k:<3}"
                  f"{err_txt}   {top} ({counts[top]})", flush=True)
    name = args.truth + ("_keepedge" if args.keep_edge else "")
    out = Path(args.out) if args.out else RESULTS / f"window_study_{name}.csv"
    _write_csv(out, rows)
    print(f"\n{time.perf_counter() - t_all:.0f} s;  written: {out}")


def cmd_dump(args):
    """Save every member's fit for each synthetic data set (edge fits ranked).

    The edge rule can then be applied afterwards with any tolerance.
    """
    label, true_key, (tau0_t, m_t, n_t), fun, centre = TRUTH_LIB[args.truth]
    decades = [float(x) for x in args.decades.split(",")]
    noises = [float(x) for x in args.noises.split(",")]
    rows = []
    for D in decades:
        npts = int(round(args.ppd * D)) + 1
        gd = np.geomspace(centre * 10 ** (-D / 2), centre * 10 ** (D / 2), npts)
        for s in noises:
            for seed in range(args.seeds):
                rng = np.random.default_rng([seed, int(round(10 * D)),
                                             int(round(1e4 * s))])
                tau = fun(gd) * (1.0 + s * rng.standard_normal(gd.size))
                for r in fit_family(gd, tau, keep_edge=True):
                    rows.append(dict(truth=args.truth, true_model=true_key,
                                     decades=D, noise=s, seed=seed, N=npts,
                                     model=r["model"], k=r["k"], S=r["S"],
                                     AICc=r["AICc"], tau0=r["tau0"], mu_p=r["mu_p"],
                                     K=r["K"], m=r["m"], n=r["n"], flags=r["flags"],
                                     tau0_true=tau0_t, m_true=m_t, n_true=n_t))
    out = Path(args.out) if args.out else RESULTS / f"dump_{args.truth}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(out, rows)
    print(f"{len(rows)} rows; written: {out}")


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def _read_two_columns(path):
    """Shear rate and stress from a CSV file; see yieldfamily.analysis.load_csv."""
    from .analysis import load_csv
    return load_csv(path)


def main():
    global EDGE
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="5P, exact-data recovery for four test models")
    ms = sub.add_parser("multistart", help="5P, noisy data vs random-start fits")
    ms.add_argument("--seeds", type=int, default=5)
    ms.add_argument("--starts", type=int, default=200)
    ms.add_argument("--noise", type=float, default=0.03)
    ms.add_argument("--case", type=int, default=None,
                    help="index 0-3 of a single test model (default: all four)")
    ms.add_argument("--out", default=None)
    se = sub.add_parser("select", help="which model AICc picks on synthetic data")
    se.add_argument("--seeds", type=int, default=5)
    se.add_argument("--noise", type=float, default=0.03)
    se.add_argument("--only", default=None,
                    help="comma-separated truth keys, e.g. 5P,HB (default: the five)")
    se.add_argument("--out", default=None)
    se.add_argument("--keep-edge", action="store_true",
                    help="rank fits on a degenerate edge too (old behaviour)")
    ft = sub.add_parser("fit", help="all models on a two-column CSV of rate, stress")
    ft.add_argument("datafile")
    ft.add_argument("--keep-edge", action="store_true",
                    help="rank fits on a degenerate edge too (old behaviour)")
    wi = sub.add_parser("window", help="model selection vs window width and noise")
    wi.add_argument("--truth", default="5P", choices=list(TRUTH_LIB))
    wi.add_argument("--decades", default="3,4,5,6,7,8")
    wi.add_argument("--noises", default="0.005,0.01,0.02,0.03,0.05")
    wi.add_argument("--seeds", type=int, default=10)
    wi.add_argument("--ppd", type=int, default=8, help="points per decade")
    wi.add_argument("--keep-edge", action="store_true",
                    help="rank fits on a degenerate edge too (old behaviour);"
                         " output gets the suffix _keepedge")
    wi.add_argument("--out", default=None,
                    help="CSV file to write (default results/window_study_<truth>.csv)")
    du = sub.add_parser("dump", help="save all member fits per synthetic data set")
    du.add_argument("--truth", default="5P", choices=list(TRUTH_LIB))
    du.add_argument("--decades", default="4,5,6,7")
    du.add_argument("--noises", default="0.005,0.01,0.02,0.03")
    du.add_argument("--seeds", type=int, default=10)
    du.add_argument("--ppd", type=int, default=8)
    du.add_argument("--out", default=None)
    for sp in (ft, se, wi):
        sp.add_argument("--edge", type=float, default=EDGE,
                        help=f"tolerance of the degenerate-edge rule (default {EDGE})")
    args = ap.parse_args()
    EDGE = getattr(args, "edge", EDGE)
    {"demo": cmd_demo, "dump": cmd_dump, "multistart": cmd_multistart, "select": cmd_select,
     "fit": cmd_fit, "window": cmd_window}[args.cmd](args)


if __name__ == "__main__":
    main()
