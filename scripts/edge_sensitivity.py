#!/usr/bin/env python3
"""Sensitivity of AICc model selection to the tolerance of the degenerate-edge rule.

Reads results/family_fits_sensitivity.csv (every member's fit for each
synthetic data set, written by `fivep_fit.py dump`) and applies the edge
rule afterwards for several tolerances e:

    n -> 0 :  free n (not the CY branch, m < 0) and n < N_LO + e
    n ~ m  :  free n, a gdot^m term in the model, and |n - m| < e

e = 0 ranks every fit (no exclusion).  Writes results/edge_sensitivity.csv
and prints, per test model and tolerance, the share of data sets in which
AICc picks the true model and the median relative error of the yield stress
from the AICc winner.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_LO = 0.02
TOLS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.10]
FREE_N = {"5P", "GC", "GB", "T0", "HB"}
HAS_M_TERM = {"5P", "GB", "T0"}


def excluded(r, e):
    if r["model"] not in FREE_N or e <= 0:
        return False
    m, n = float(r["m"]), float(r["n"])
    cy_branch = r["model"] == "T0" and m < 0
    if not cy_branch and n < N_LO + e:
        return True
    return r["model"] in HAS_M_TERM and abs(n - m) < e


def aicc(r):
    """AICc with the error variance counted as a parameter (k + 1)."""
    N, kk, S = int(r["N"]), int(r["k"]) + 1, float(r["S"])
    return N * np.log(S / N) + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)


def main():
    rows = list(csv.DictReader(open(ROOT / "results" / "family_fits_sensitivity.csv")))
    sets = defaultdict(list)
    for r in rows:
        sets[(r["truth"], r["decades"], r["noise"], r["seed"])].append(r)

    out = []
    for e in TOLS:
        for key, fits in sets.items():
            keep = [r for r in fits if not excluded(r, e)] or fits
            win = min(keep, key=aicc)
            tau0_true = float(win["tau0_true"])
            out.append(dict(tol=e, truth=key[0], decades=float(key[1]),
                            noise=float(key[2]), seed=int(key[3]),
                            true_model=win["true_model"], winner=win["model"],
                            true_picked=win["model"] == win["true_model"],
                            true_excluded=any(r["model"] == r["true_model"]
                                              and excluded(r, e) for r in fits),
                            tau0_err=abs(float(win["tau0"]) / tau0_true - 1.0)))
    path = ROOT / "results" / "edge_sensitivity.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    truths = sorted({o["truth"] for o in out})
    print("share of data sets with the true model picked / median |tau0 error| of the winner")
    print(f"{'truth':<10}" + "".join(f"{'e = %g' % e:>16}" for e in TOLS))
    for t in truths:
        cells = []
        for e in TOLS:
            sub = [o for o in out if o["truth"] == t and o["tol"] == e]
            cells.append(f"{np.mean([o['true_picked'] for o in sub]):6.0%} /"
                         f"{np.median([o['tau0_err'] for o in sub]):6.1%}")
        print(f"{t:<10}" + "".join(f"{c:>16}" for c in cells))
    print("true model itself excluded (share of data sets):")
    for t in truths:
        print(f"{t:<10}" + "".join(
            f"{np.mean([o['true_excluded'] for o in out if o['truth'] == t and o['tol'] == e]):>16.0%}"
            for e in TOLS))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
