#!/usr/bin/env python3
"""Refit every archived fit under the likelihood of the noise generator and rank again.

The synthetic data are tau_i = f_i (1 + sigma z_i), z_i standard normal, so with
sigma profiled out
    -2 ln L = N ln(Q/N) + 2 sum ln f_i + const,   Q = sum ((tau_i - f_i)/f_i)^2.
The archived fits minimize S = sum (f_i/tau_i - 1)^2 instead.  Each archived fit
(results/archive/*.csv) is used as the starting point of a bounded minimization
of -2 ln L for the same member, on the same data (regenerated from the same
seeds); the edge flags are recomputed from the refitted exponents, and the
members are ranked by
    AICc_L = -2 ln L + 2k' + 2k'(k'+1)/(N - k' - 1),  k' = k + 1,
with the edge rule.  Output: results/likelihood_refit_<name>.csv, one row per
data set, with the winner and yield stress under the working criterion (k1)
and under the likelihood (L).

Usage: python3 scripts/likelihood_refit.py <archive name>  (e.g. window_5P_4)
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fivep_fit as fp  # noqa: E402
from controls import CONTROLS  # noqa: E402

ARC = ROOT / "results" / "archive"
PPD = 8
EDGE = fp.EDGE

# free parameters of each member, in natural units: names and how to build
# (tau0, mu_p, K, m, n) from them
FREE = {
    "5P": ("tau0", "mu_p", "K", "m", "n"),
    "GC": ("tau0", "K", "m", "n"),
    "GB": ("tau0", "mu_p", "K", "n"),
    "T0": ("mu_p", "K", "m", "n"),
    "HC": ("tau0", "mu_p", "m"),
    "HB": ("tau0", "K", "n"),
    "MB": ("tau0", "mu_p", "K"),
    "CTS": ("tau0", "mu_p", "K"),
}
FIXED = {"GC": {"mu_p": 0.0}, "GB": {"m": 1.0}, "T0": {"tau0": 0.0},
         "HC": {"K": 0.0}, "HB": {"m": 1.0, "mu_p": 0.0},
         "MB": {"m": 1.0, "n": 2.0}, "CTS": {"m": 1.0, "n": 0.5}}


def stress(p, gd):
    t0, mu, K, m, n = p["tau0"], p["mu_p"], p["K"], p["m"], p["n"]
    with np.errstate(all="ignore"):
        base = (mu * gd) ** m + K * gd ** n
        if t0 > 0:
            base = base + t0 ** m
        return base ** (1.0 / m)


def nll(f, tau):
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        return np.inf
    Q = np.sum(((tau - f) / f) ** 2)
    return tau.size * math.log(Q / tau.size) + 2.0 * np.sum(np.log(f))


def refit(r, gd, tau):
    key = r["model"]
    names = FREE[key]
    nat = {k: float(r[k]) if r[k] not in ("", "nan") else 0.0
           for k in ("tau0", "mu_p", "K", "m", "n")}
    if key == "HC":
        nat["n"] = nat["m"]
    nat.update(FIXED.get(key, {}))
    neg = key == "T0" and nat["m"] < 0
    # coefficients are optimized as tau0, mu_p, K themselves (bounds >= 0);
    # scale each by its starting value so that the problem is well conditioned
    x0, lo, hi, scale = [], [], [], []
    for k in names:
        v = nat[k]
        if k in ("tau0", "mu_p", "K"):
            s = v if v > 0 else 1.0
            x0.append(v / s), lo.append(0.0), hi.append(None), scale.append(s)
        elif k == "m":
            x0.append(v), scale.append(1.0)
            lo.append(fp.M_NEG[0] if neg else fp.M_LO)
            hi.append(fp.M_NEG[1] if neg else fp.M_HI)
        else:   # n; on the CY branch n = m + a with a in (A_LO, A_HI)
            x0.append(v), scale.append(1.0)
            lo.append(None if neg else fp.N_LO), hi.append(None if neg else fp.N_HI)

    def build(x):
        p = dict(nat)
        for k, v, s in zip(names, x, scale):
            p[k] = v * s
        if key == "HC":
            p["n"] = p["m"]
        return p

    def obj(x):
        p = build(x)
        if neg and not (fp.A_LO <= p["n"] - p["m"] <= fp.A_HI):
            return 1e10
        v = nll(stress(p, gd), tau)
        return v if np.isfinite(v) else 1e10

    f0 = stress(build(np.array(x0)), gd)
    S_regen = float(np.sum((f0 / tau - 1.0) ** 2))
    start = obj(np.array(x0))
    best_x, best_v = np.array(x0), start
    for method in ("L-BFGS-B", "Powell"):
        try:
            res = minimize(obj, best_x, method=method, bounds=list(zip(lo, hi)),
                           options={"maxiter": 4000})
            if res.fun < best_v:
                best_x, best_v = res.x, float(res.fun)
        except Exception:
            pass
    p = build(best_x)
    flags = []
    free_n = "n" in names
    if free_n and not neg and p["n"] < fp.N_LO + EDGE:
        flags.append("n->0")
    if free_n and key in ("5P", "GB", "T0") and abs(p["n"] - p["m"]) < EDGE:
        flags.append("n~m")
    return p, best_v, start, flags, S_regen


def aicc(v, N, k):
    kk = k + 1
    return v + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)


def rank(fits, score, edge):
    exc = [edge(f) for f in fits]
    if all(exc):
        exc = [False] * len(fits)
    sc = [score(f) for f in fits]
    ok = [i for i in range(len(fits)) if not exc[i]]
    best = min(ok, key=lambda i: sc[i])
    return best, sc, exc


def data_for(r):
    D, s, seed = float(r["decades"]), float(r["noise"]), int(r["seed"])
    truth = r["truth"]
    if r["study"] == "window":
        fun, centre = fp.TRUTH_LIB[truth][3], fp.TRUTH_LIB[truth][4]
        gd = np.geomspace(centre * 10 ** (-D / 2), centre * 10 ** (D / 2), int(round(PPD * D)) + 1)
        rng = np.random.default_rng([seed, int(round(10 * D)), int(round(1e4 * s))])
    else:
        fun = fp.TRUTH_LIB[truth][3] if r["study"] == "select" else CONTROLS[truth][2]
        gd = np.geomspace(0.01, 1000.0, 41)
        rng = np.random.default_rng(seed)
    tau = fun(gd) * (1.0 + s * rng.standard_normal(gd.size))
    return gd, tau


def main(name):
    rows = list(csv.DictReader(open(ARC / f"{name}.csv")))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["truth"], r["decades"], r["noise"], r["seed"])].append(r)
    out = []
    for key, fits in groups.items():
        gd, tau = data_for(fits[0])
        N = gd.size
        S_chk = 0.0
        ref = []
        for f in fits:
            p, v, v0, flags, S_regen = refit(f, gd, tau)
            S_chk = max(S_chk, abs(S_regen / float(f["S"]) - 1))
            ref.append(dict(model=f["model"], k=int(f["k"]), p=p, v=v, v0=v0, flags=flags,
                            S=float(f["S"]), old_flags=f["flags"]))
        # working criterion (k + 1) on the archived fits, edge rule on archived flags
        i1, _, _ = rank(ref, lambda f: N * math.log(f["S"] / N) + 2 * (f["k"] + 1)
                        + 2 * (f["k"] + 1) * (f["k"] + 2) / (N - f["k"] - 2),
                        lambda f: ("n->0" in f["old_flags"]) or ("n~m" in f["old_flags"]))
        iL, scL, excL = rank(ref, lambda f: aicc(f["v"], N, f["k"]), lambda f: bool(f["flags"]))
        true_model = fits[0]["true_model"]
        jt = [i for i, f in enumerate(ref) if f["model"] == true_model]
        dT = (scL[jt[0]] - scL[iL]) if jt and not excL[jt[0]] else float("inf")
        five = next(f for f in ref if f["model"] == "5P")
        out.append(dict(study=fits[0]["study"], truth=key[0], decades=float(key[1]),
                        noise=float(key[2]), seed=int(key[3]), true_model=true_model,
                        tau0_true=float(fits[0]["tau0_true"]),
                        winner_k1=ref[i1]["model"], winner_L=ref[iL]["model"],
                        tau0_k1=float(fits[[f["model"] for f in fits].index(ref[i1]["model"])]["tau0"]),
                        tau0_L=ref[iL]["p"]["tau0"], tau0_5p_L=five["p"]["tau0"],
                        true_dAICc_L=dT, winner_L_flags=" ".join(ref[iL]["flags"]),
                        max_gain=max(f["v0"] - f["v"] for f in ref), S_check=S_chk))
    path = ROOT / "results" / f"likelihood_refit_{name}.csv"
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    same = sum(o["winner_k1"] == o["winner_L"] for o in out)
    print(f"{name}: {len(out)} data sets, same winner {same}, worst S check {max(o['S_check'] for o in out):.1e}",
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
