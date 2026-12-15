#!/usr/bin/env python3
"""Archive every member's fit for every synthetic data set of the studies.

One row per realization and candidate model, with everything needed to
re-rank the candidates under any scoring convention without refitting:

    S      sum of squared relative residuals (tau_fit/tau_obs - 1)^2, Eq. (11)
    Q      sum of ((tau_obs - tau_fit)/tau_fit)^2
    sumlog sum of ln tau_fit
so that, for independent relative Gaussian noise on the true stress,
-2 ln L (variance profiled) = N ln(Q/N) + 2 sumlog + N (1 + ln 2 pi),
evaluated at the fitted parameters (which minimize S, not this likelihood).

Data sets are generated with the same seeds as the original studies, so the
fits are identical to those behind the published tables and figures.

Usage:
  python3 scripts/archive_fits.py window <truth> <decades>   # one row of a map
  python3 scripts/archive_fits.py select                     # Table 5 data sets
Writes results/archive/<name>.csv.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

OUT = ROOT / "results" / "archive"
NOISES = [0.005, 0.01, 0.02, 0.03, 0.05]
SEEDS = 20
PPD = 8


def predict(r, gd):
    m, n = r["m"], r["n"]
    y = r["A"] + r["B"] * gd ** m
    if math.isfinite(n) and r["C"] > 0:
        y = y + r["C"] * gd ** n
    return y ** (1.0 / m)


def rows_for(gd, tau, meta):
    out = []
    for r in fp.fit_family(gd, tau, keep_edge=True):
        f = predict(r, gd)
        Q = float(np.sum(((tau - f) / f) ** 2))
        out.append(dict(meta, N=gd.size, gd_min=gd[0], gd_max=gd[-1],
                        model=r["model"], k=r["k"], S=r["S"],
                        S_check=float(np.sum((f / tau - 1) ** 2)), Q=Q,
                        sumlog=float(np.sum(np.log(f))), flags=r["flags"],
                        tau0=r["tau0"], mu_p=r["mu_p"], K=r["K"], m=r["m"], n=r["n"]))
    return out


def write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} rows -> results/archive/{name}.csv", flush=True)


def window(truth, D):
    label, true_key, (tau0_t, m_t, n_t), fun, centre = fp.TRUTH_LIB[truth]
    npts = int(round(PPD * D)) + 1
    gd = np.geomspace(centre * 10 ** (-D / 2), centre * 10 ** (D / 2), npts)
    rows = []
    for s in NOISES:
        for seed in range(SEEDS):
            rng = np.random.default_rng([seed, int(round(10 * D)), int(round(1e4 * s))])
            tau = fun(gd) * (1.0 + s * rng.standard_normal(gd.size))
            rows += rows_for(gd, tau, dict(study="window", truth=truth, true_model=true_key,
                                           decades=D, noise=s, seed=seed, tau0_true=tau0_t))
    write(rows, f"window_{truth}_{D:g}")


def select():
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    for key in ("5P", "GB", "HB", "HC", "CY"):
        label, true_key, (tau0_t, m_t, n_t), fun, centre = fp.TRUTH_LIB[key]
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            tau = fun(gd) * (1.0 + 0.03 * rng.standard_normal(gd.size))
            rows += rows_for(gd, tau, dict(study="select", truth=key, true_model=true_key,
                                           decades=5.0, noise=0.03, seed=seed, tau0_true=tau0_t))
    write(rows, "select")


if __name__ == "__main__":
    if sys.argv[1] == "window":
        window(sys.argv[2], float(sys.argv[3]))
    else:
        select()
