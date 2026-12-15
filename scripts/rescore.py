#!/usr/bin/env python3
"""Rank the archived fits (results/archive) under three scoring conventions.

  kmodel : AICc with k = number of model parameters (the earlier convention)
  k1     : AICc with k + 1, the error variance counted (the convention used now)
  gauss  : full Gaussian likelihood of relative noise on the true stress,
           -2 ln L = N ln(Q/N) + 2 sum ln tau_fit + const, with k + 1,
           evaluated at the fitted parameters (sensitivity check)

Fits on a degenerate edge (n -> 0 or n ~ m) are left out of the ranking, as in
fivep_fit.fit_family; if every fit is on an edge, all are ranked.

Writes, from the k1 ranking, the files the figures and tables read
(results/window_study_<truth>_s20.csv, results/model_selection_s20.csv), and
results/selection_sensitivity.csv with the winner and the support of the
true model under all three conventions for every realization.  Before the
first rewrite, the earlier files are kept as *_kmodel.csv.  Also checks that
the kmodel ranking reproduces the earlier files exactly.
"""
import csv
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

RES = ROOT / "results"
ARC = RES / "archive"
CONV = ("kmodel", "k1", "gauss")


def score(r, conv):
    N, k, S = int(r["N"]), int(r["k"]), float(r["S"])
    kk = k if conv == "kmodel" else k + 1
    pen = 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)
    if conv == "gauss":
        Q, sl = float(r["Q"]), float(r["sumlog"])
        return N * math.log(Q / N) + 2 * sl + pen
    return N * math.log(S / N) + pen


def on_edge(r):
    return ("n->0" in r["flags"]) or ("n~m" in r["flags"])


def rank(fits, conv):
    exc = {id(r): on_edge(r) for r in fits}
    if all(exc.values()):
        exc = {k: False for k in exc}
    sc = {id(r): score(r, conv) for r in fits}
    ranked = sorted([r for r in fits if not exc[id(r)]], key=lambda r: sc[id(r)])
    amin = sc[id(ranked[0])]
    d = {r["model"]: (sc[id(r)] - amin, exc[id(r)]) for r in fits}
    return ranked[0], d


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["truth"], float(r["decades"]), float(r["noise"]), int(r["seed"]))].append(r)
    return g


def num(x):
    return float(x) if x not in ("", None) else float("nan")


def window_rows(fits, conv):
    win, d = rank(fits, conv)
    f0 = fits[0]
    truth = f0["truth"]
    label, true_key, (tau0_t, m_t, n_t), fun, centre = fp.TRUTH_LIB[truth]
    tru = next(r for r in fits if r["model"] == true_key)
    five = next(r for r in fits if r["model"] == "5P")
    dt, ex = d[true_key]
    return dict(truth=truth, decades=float(f0["decades"]), noise=float(f0["noise"]),
                seed=int(f0["seed"]), points=int(f0["N"]), gd_min=num(f0["gd_min"]),
                gd_max=num(f0["gd_max"]), winner=win["model"], winner_flags=win["flags"],
                winner_on_edge=on_edge(win), true_picked=win["model"] == true_key,
                true_dAICc=np.inf if ex else dt, true_excluded=ex,
                tau0_winner=num(win["tau0"]), tau0_truemodel=num(tru["tau0"]),
                tau0_5p=num(five["tau0"]), m_5p=num(five["m"]), n_5p=num(five["n"]),
                flags_5p=five["flags"], m_truemodel=num(tru["m"]), n_truemodel=num(tru["n"]),
                tau0_true=tau0_t, m_true=m_t, n_true=n_t)


def write(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def keep_old(path):
    old = path.with_name(path.stem + "_kmodel.csv")
    if not old.exists():
        shutil.copy(path, old)
    return old


def main():
    sens = []
    for truth in ("5P", "5P-sep", "GB"):
        rows = []
        for f in sorted(ARC.glob(f"window_{truth}_*.csv")):
            rows += list(csv.DictReader(open(f)))
        g = groups(rows)
        out = {c: [window_rows(v, c) for _, v in sorted(g.items())] for c in CONV}
        path = RES / f"window_study_{truth}_s20.csv"
        old = list(csv.DictReader(open(keep_old(path))))
        oldkey = {(float(r["decades"]), float(r["noise"]), int(r["seed"])): r["winner"] for r in old}
        same = sum(oldkey[(r["decades"], r["noise"], r["seed"])] == r["winner"] for r in out["kmodel"])
        print(f"{truth}: kmodel ranking reproduces {same}/{len(old)} earlier winners")
        write(path, out["k1"])
        for a, b, c in zip(*(out[c] for c in CONV)):
            sens.append(dict(study="window", truth=truth, decades=a["decades"], noise=a["noise"],
                             seed=a["seed"],
                             **{f"winner_{n}": x["winner"] for n, x in zip(CONV, (a, b, c))},
                             **{f"close_{n}": x["true_dAICc"] < 2 for n, x in zip(CONV, (a, b, c))},
                             **{f"tau0_{n}": x["tau0_winner"] for n, x in zip(CONV, (a, b, c))},
                             tau0_true=a["tau0_true"]))
    # Table 4 data sets
    rows = list(csv.DictReader(open(ARC / "select.csv")))
    g = groups(rows)
    path = RES / "model_selection_s20.csv"
    old = list(csv.DictReader(open(keep_old(path))))
    new, same, n_old = [], 0, 0
    oldwin = {}
    for r in old:
        if float(r["dAICc"]) == 0.0 and r["excluded"] == "False":
            oldwin[(r["true_model"], int(r["seed"]))] = r["model"]
    for (truth, D, s, seed), fits in sorted(g.items()):
        label, true_key = fp.TRUTH_LIB[truth][0], fp.TRUTH_LIB[truth][1]
        res = {}
        for c in CONV:
            res[c] = rank(fits, c)
        n_old += 1
        same += oldwin.get((label, seed)) == res["kmodel"][0]["model"]
        win, d = res["k1"]
        sc = {r["model"]: score(r, "k1") for r in fits}
        ranked = [r for r in fits if not d[r["model"]][1]]
        amin = min(sc[r["model"]] for r in ranked)
        wsum = sum(math.exp(-0.5 * (sc[r["model"]] - amin)) for r in ranked)
        for r in sorted(fits, key=lambda r: (d[r["model"]][1], d[r["model"]][0])):
            dd, ex = d[r["model"]]
            new.append(dict(true_model=label, seed=seed, model=r["model"], dAICc=dd,
                            weight=float("nan") if ex else math.exp(-0.5 * dd) / wsum,
                            excluded=ex, rms=math.sqrt(float(r["S"]) / int(r["N"])),
                            tau0=num(r["tau0"]), mu_p=num(r["mu_p"]), K=num(r["K"]),
                            m=num(r["m"]), n=num(r["n"]), flags=r["flags"]))
        sens.append(dict(study="select", truth=truth, decades=D, noise=s, seed=seed,
                         **{f"winner_{c}": res[c][0]["model"] for c in CONV},
                         **{f"close_{c}": (not res[c][1][true_key][1]) and res[c][1][true_key][0] < 2
                            for c in CONV},
                         **{f"tau0_{c}": num(res[c][0]["tau0"]) for c in CONV},
                         tau0_true=fp.TRUTH_LIB[truth][2][0]))
    print(f"select: kmodel ranking reproduces {same}/{n_old} earlier winners")
    write(path, new)
    write(RES / "selection_sensitivity.csv", sens)
    # summary
    for study in ("window", "select"):
        sub = [r for r in sens if r["study"] == study]
        for a, b in (("kmodel", "k1"), ("k1", "gauss")):
            dw = sum(r[f"winner_{a}"] != r[f"winner_{b}"] for r in sub)
            dc = sum(r[f"close_{a}"] != r[f"close_{b}"] for r in sub)
            print(f"{study}: {a} vs {b}: winner differs in {dw}/{len(sub)},"
                  f" support (dAICc<2) differs in {dc}/{len(sub)}")


if __name__ == "__main__":
    main()
