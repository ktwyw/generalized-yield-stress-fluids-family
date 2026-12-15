#!/usr/bin/env python3
"""Is it the width of the window or the number of points?  (paper Sec. 3.6)

In the window study a window of W decades holds 8 W + 1 rates, so width and
sample size grow together.  This check separates them for the 5P test fluid
at 1 % noise, 20 data sets per design, windows centred at 50 1/s:

  fixed N = 41 points over W = 3, 5 and 8 decades;
  N = 65 points (as many as the 8-decade window of the study) over 3 decades.

For each design: in how many data sets AICc (with the edge rule) picks the
5P model, and the median error of the yield stress of the selected member.
Writes results/fixed_n_check.csv.
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

TRUTH = (5.0, 0.10, 1.0, 0.5, 0.20)
NOISE, SEEDS, CENTRE = 0.01, 20, 50.0
DESIGNS = [(3, 41), (5, 41), (8, 41), (3, 65)]


def one(job):
    W, N, seed = job
    gd = CENTRE * np.logspace(-W / 2, W / 2, N)
    rng = np.random.default_rng(1000 * W + 10 * N + seed)
    tau = fp.tau5p(gd, *TRUTH) * (1.0 + NOISE * rng.standard_normal(N))
    fits = fp.fit_family(gd, tau, keep_edge=True)
    ranked = [f for f in fits if not fp.on_edge(f)] or fits
    win = min(ranked, key=lambda f: f["AICc"])
    return dict(decades=W, points=N, seed=seed, winner=win["model"], tau0_winner=win["tau0"],
                picked=win["model"] == "5P")


def main():
    jobs = [(W, N, s) for W, N in DESIGNS for s in range(SEEDS)]
    with Pool() as pool:
        rows = pool.map(one, jobs)
    with open(ROOT / "results" / "fixed_n_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for W, N in DESIGNS:
        sub = [r for r in rows if r["decades"] == W and r["points"] == N]
        err = np.median([abs(r["tau0_winner"] / TRUTH[0] - 1.0) for r in sub])
        print(f"{W} decades, {N} points: 5P picked in {sum(r['picked'] for r in sub)}/{len(sub)}, "
              f"median tau0 error {100 * err:.0f}%")


if __name__ == "__main__":
    main()
