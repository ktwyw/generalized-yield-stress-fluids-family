#!/usr/bin/env python3
"""Independent check of the start-free 5P fit on difficult cases.

Two independent optimizers minimize the same objective, Eq. (11), in the same
box as the start-free fit:
  DE  scipy differential_evolution (global, population-based) on
      (log10 tau0, log10 mu_p, log10 K, m, n), followed by a bounded
      trust-region polish in natural parameters, so that a coefficient can
      reach zero;
  MS  the best of 200 bounded trust-region fits from random starts
      (fivep_fit.multistart).
Cases (41 rates over 0.01-1000 1/s; noise-free and 1% noise, seeds 0-4):
  face      Heinz-Casson data (K = 0, a coefficient on its bound), m = 0.7
  n_low     5P with n = 0.05, close to the lower bound 0.02 and to the edge n -> 0
  n_near_m  5P with n = 0.45, m = 0.5 (near coalescence)
  between   5P with m = 0.5125, halfway between two points of the m grid
  gb_low_n  GB data with n = 0.1 fitted with the full 5P model
  base      the 5P test fluid
For each, the objectives, the largest relative difference between predicted
stresses over the data rates, and the parameter vectors are written to
results/boundary_benchmark.csv.
"""
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

CASES = {
    "face": (5.0, 0.10, 0.0, 0.7, 0.7),
    "n_low": (5.0, 0.10, 1.0, 0.5, 0.05),
    "n_near_m": (5.0, 0.10, 1.0, 0.5, 0.45),
    "between": (5.0, 0.10, 1.0, 0.5125, 0.20),
    "gb_low_n": (5.0, 0.05, 4.0, 1.0, 0.10),
    "base": (5.0, 0.10, 1.0, 0.5, 0.20),
}
LB = np.array([0.0, 0.0, 0.0, fp.M_LO, fp.N_LO])
UB = np.array([1e4, 1e3, 1e4, fp.M_HI, fp.N_HI])


def resid(p, gd, tau):
    with np.errstate(all="ignore"):
        r = fp.tau5p(gd, *p) / tau - 1.0
    return np.where(np.isfinite(r), r, 1e6)


def de_fit(gd, tau, seed):
    def S_log(q):
        p = np.array([10 ** q[0], 10 ** q[1], 10 ** q[2], q[3], q[4]])
        return float(np.sum(resid(p, gd, tau) ** 2))
    bounds = [(-6, 4), (-8, 3), (-8, 4), (fp.M_LO, fp.M_HI), (fp.N_LO, fp.N_HI)]
    r = differential_evolution(S_log, bounds, seed=seed, popsize=40, maxiter=3000,
                               tol=1e-12, polish=False)
    p0 = np.array([10 ** r.x[0], 10 ** r.x[1], 10 ** r.x[2], r.x[3], r.x[4]])
    best = p0, float(np.sum(resid(p0, gd, tau) ** 2))
    # polish in natural parameters, from the DE point and with each coefficient
    # set to zero in turn, so that a face of the box can be reached
    for z in (None, 0, 1, 2):
        q = p0.copy()
        if z is not None:
            q[z] = 0.0
        s = least_squares(resid, q, args=(gd, tau), bounds=(LB, UB), method="trf",
                          x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=5000)
        S = float(np.sum(s.fun ** 2))
        if S < best[1]:
            best = s.x, S
    return best


def main(cases):
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    for case in cases:
        truth = CASES[case]
        for noise in (0.0, 0.01):
            for seed in range(5 if noise > 0 else 1):
                rng = np.random.default_rng(100 + seed)
                tau = fp.tau5p(gd, *truth) * (1.0 + noise * rng.standard_normal(gd.size))
                t0 = time.perf_counter()
                sf = fp.fit_5p(gd, tau)
                t_sf = time.perf_counter() - t0
                p_sf = np.array([sf[k] for k in fp.NAMES])
                S_sf = float(np.sum(resid(p_sf, gd, tau) ** 2))
                t0 = time.perf_counter()
                p_de, S_de = de_fit(gd, tau, seed)
                t_de = time.perf_counter() - t0
                S_ms_all, p_ms = fp.multistart(gd, tau, 200, np.random.default_rng(2000 + seed))
                S_ms = float(np.min(S_ms_all))
                f_sf = fp.tau5p(gd, *p_sf)
                floor = 1e-30
                rows.append(dict(
                    case=case, noise=noise, seed=seed, S_sf=S_sf, S_de=S_de, S_ms=S_ms,
                    rel_de=(S_de - S_sf) / max(S_sf, floor), rel_ms=(S_ms - S_sf) / max(S_sf, floor),
                    dtau_de=float(np.max(np.abs(fp.tau5p(gd, *p_de) / f_sf - 1))),
                    dtau_ms=float(np.max(np.abs(fp.tau5p(gd, *p_ms) / f_sf - 1))),
                    t_sf=t_sf, t_de=t_de, flags_sf=sf["flags"],
                    **{f"{k}_sf": v for k, v in zip(fp.NAMES, p_sf)},
                    **{f"{k}_de": v for k, v in zip(fp.NAMES, p_de)},
                    **{f"{k}_ms": v for k, v in zip(fp.NAMES, p_ms)}))
                r = rows[-1]
                print(f"{case:<9} {noise:4.2f} {seed}  S_sf {S_sf:.3e}  DE {r['rel_de']:+.1e}"
                      f"  MS {r['rel_ms']:+.1e}  dtau {r['dtau_de']:.1e} {r['dtau_ms']:.1e}"
                      f"  m,n sf {p_sf[3]:.3f},{p_sf[4]:.3f}  de {p_de[3]:.3f},{p_de[4]:.3f}"
                      f"  {sf['flags']}", flush=True)
    name = "boundary_benchmark" + ("" if len(cases) == len(CASES) else "_" + "_".join(cases))
    with open(ROOT / "results" / f"{name}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def merge():
    rows = []
    for case in CASES:
        rows += list(csv.DictReader(open(ROOT / "results" / f"boundary_benchmark_{case}.csv")))
    with open(ROOT / "results" / "boundary_benchmark.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    # python3 scripts/boundary_benchmark.py [case ...]   (no case: all; "merge": join files)
    if sys.argv[1:] == ["merge"]:
        merge()
    else:
        main(sys.argv[1:] or list(CASES))
