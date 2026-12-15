#!/usr/bin/env python3
"""Sensitivity of the start-free 5P fit to the search grids, and timing.

Refits the 40 noisy data sets of the random-start comparison (four test
models, seeds 0-9, 3% noise, 41 rates from 0.01 to 1000 1/s) with three grids:
  coarse : 39 values of m, 300 values of n
  default: 77 values of m, 600 values of n
  fine   : 153 values of m, 1200 values of n
and records S for each.  Also times one 5P fit, one fit of the whole family
and 200 random-start fits on the same data set.

Writes results/grid_sensitivity.csv and results/timing.csv.
"""
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
RES = ROOT / "results"
GRIDS = {"coarse": (39, 300), "default": (77, 600), "fine": (153, 1200)}
_n_roots_orig = fp._n_roots


def fit_with_grid(gd, tau, n_m, n_n):
    fp._n_roots = lambda X, y, w, m, spec: _n_roots_orig(X, y, w, m, spec, ngrid=n_n)
    try:
        return fp.fit_model(gd, tau, fp.SPEC_5P, n_m=n_m)
    finally:
        fp._n_roots = _n_roots_orig


def main():
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    for case, truth in fp.TRUTHS.items():
        for seed in range(10):
            tau = fp.make_data(truth, gd, 0.03, np.random.default_rng(seed))
            row = dict(case=case, seed=seed)
            for name, (n_m, n_n) in GRIDS.items():
                row[f"S_{name}"] = fit_with_grid(gd, tau, n_m, n_n)["S"]
            rows.append(row)
    with open(RES / "grid_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d = [max(abs(r["S_coarse"] / r["S_default"] - 1), abs(r["S_fine"] / r["S_default"] - 1))
         for r in rows]
    print(f"{len(rows)} data sets; largest relative change of S between grids: {max(d):.2e}")
    print(f"data sets with change > 1e-6: {sum(x > 1e-6 for x in d)}")

    # timing on the first data set of the 5P (m = 0.5) test model
    tau = fp.make_data(fp.TRUTHS["5P, m = 0.5"], gd, 0.03, np.random.default_rng(0))
    t = {}
    t0 = time.perf_counter(); [fp.fit_5p(gd, tau) for _ in range(5)]
    t["fit_5p_s"] = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter(); [fp.fit_family(gd, tau) for _ in range(3)]
    t["fit_family_s"] = (time.perf_counter() - t0) / 3
    t0 = time.perf_counter(); fp.multistart(gd, tau, 200, np.random.default_rng(1))
    t["multistart_200_s"] = time.perf_counter() - t0
    with open(RES / "timing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t))
        w.writeheader()
        w.writerow(t)
    print({k: round(v, 2) for k, v in t.items()})


if __name__ == "__main__":
    main()
