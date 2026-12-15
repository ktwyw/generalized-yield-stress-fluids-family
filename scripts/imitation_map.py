#!/usr/bin/env python3
"""When does a fluid without a yield stress look like one?  (paper Sec. 3.4, Fig. 5b)

True model: the T0 control of Table 4 with the exponent n varied from 0.02 (the
lower bound of the search box) to 0.3,
    tau^0.5 = (0.1 gdot)^0.5 + gdot^n,     no yield stress,
sampled at 8 points per decade over windows of D = 3-8 decades centred on the
geometric centre of the control window (sqrt(0.01 * 1000) = 3.16 1/s), with 3%
relative Gaussian noise, 10 data sets per cell.  Every member is fitted
(fit_family with keep_edge=True); for each data set we store the winner without
the edge rule, the winner with it, whether that winner has a yield stress, its
tau0 relative to the lowest true stress in the window, and the ambiguity flag.

    python scripts/imitation_map.py run 0.03     # one exponent (all windows and seeds)
    python scripts/imitation_map.py merge        # results/imitation_map.csv
Running the nine exponents in parallel takes a few minutes.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

NS = (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)
DECADES = (3, 4, 5, 6, 7, 8)
SEEDS = 10
CENTRE = np.sqrt(0.01 * 1000.0)
NOISE = 0.03
OUT = ROOT / "results" / "imitation"


def edge(f):
    return ("n->0" in f["flags"]) or ("n~m" in f["flags"])


def decide(fits):
    """Unscreened winner, screened winner and the ambiguity flag (as in yieldfamily.analyze)."""
    un = min(fits, key=lambda f: f["AICc"])
    ok = [f for f in fits if not edge(f)] or fits
    scr = min(ok, key=lambda f: f["AICc"])
    flag = edge(un) and un["tau0"] == 0.0 and scr["tau0"] > 0.0
    return un, scr, flag


def run(n):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for D in DECADES:
        gd = np.geomspace(CENTRE * 10 ** (-D / 2), CENTRE * 10 ** (D / 2), 8 * D + 1)
        true = fp.tau5p(gd, 0.0, 0.10, 1.0, 0.5, n)
        for seed in range(SEEDS):
            rng = np.random.default_rng([seed, D, int(round(1000 * n))])
            tau = true * (1.0 + NOISE * rng.standard_normal(gd.size))
            fits = fp.fit_family(gd, tau, keep_edge=True)
            un, scr, flag = decide(fits)
            rows.append(dict(n=n, decades=D, seed=seed, N=gd.size,
                             unscreened=un["model"], unscreened_n=un["n"],
                             unscreened_edge=edge(un), winner=scr["model"],
                             winner_tau0=scr["tau0"], yield_picked=scr["tau0"] > 0.0,
                             tau0_pct_lowest=100 * scr["tau0"] / true.min(), flag=flag))
    with open(OUT / f"n_{n:g}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"n = {n:g}: {sum(r['yield_picked'] for r in rows)}/{len(rows)} yield picks, "
          f"{sum(r['flag'] for r in rows)} flagged")


def merge():
    rows = []
    for n in NS:
        rows += list(csv.DictReader(open(OUT / f"n_{n:g}.csv")))
    with open(ROOT / "results" / "imitation_map.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"results/imitation_map.csv: {len(rows)} data sets")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]))
    else:
        merge()
