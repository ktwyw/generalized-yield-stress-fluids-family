#!/usr/bin/env python3
"""Measured example 2: concentrated emulsions with a varying continuous phase.

Data: six flow curves (75 and 85 wt.% oil, 20, 30 and 40 C) digitized from
Fig. 1 of Caggioni, Trappe & Spicer, J. Rheol. 64 (2020) 413-422
(data/external/caggioni2020_fig1_digitized.csv; scripts/digitize_emulsions.py).
Filled symbols only: 21 rates from 1 to 100 1/s, the range the source fitted.
Plot-derived values, not raw measurements.  The viscosity of the continuous
phase (Table I of the source) falls by a factor of 23 from 20 to 40 C.

For every curve:
1. every member is fitted start-free; members are ranked by AICc (k + 1)
   under the edge rule; the flag of Section 2.6 is evaluated;
2. the members with dAICc < 2 and the spread of their yield stresses;
3. the fit without the point at 100 1/s (sensitivity to the last point);
4. 100 copies with 0.5 % multiplicative noise added (the reading accuracy of
   the digitization): how often each member wins, and how often the
   Herschel-Bulkley (HB) and Caggioni et al. (CTS, their TC model) members
   come within dAICc < 2.
The fitted HB and CTS parameters are compared with Table I of the source
(TC model: sigma = sigma_y + sigma_y (gdot/gdot_c)^1/2 + eta_bg gdot, i.e. CTS
with tau0 = sigma_y, K = sigma_y gdot_c^-1/2, mu_p = eta_bg).
Writes results/emulsion_example.json and results/emulsion_example_curves.npz.
"""
import csv
import json
import math
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fivep_fit as fp  # noqa: E402
from archive_fits import predict  # noqa: E402

DATA = ROOT / "data" / "external" / "caggioni2020_fig1_digitized.csv"
N_COPIES, NOISE = 100, 0.005
# Table I of the source: HB (sigma_y, K, n) and TC (sigma_y, gdot_c, eta_bg)
TABLE_I = {"75_20": dict(HB=(6.3, 5.4, 0.63), TC=(4.6, 0.49, 0.41)),
           "75_30": dict(HB=(6.4, 4.3, 0.60), TC=(5.3, 1.0, 0.17)),
           "75_40": dict(HB=(6.0, 4.1, 0.54), TC=(5.6, 1.6, 0.06)),
           "85_20": dict(HB=(11.8, 10.4, 0.60), TC=(9.3, 0.58, 0.54)),
           "85_30": dict(HB=(12.1, 7.4, 0.58), TC=(10.5, 1.5, 0.23)),
           "85_40": dict(HB=(11.5, 7.0, 0.52), TC=(11.2, 2.3, 0.05))}


def load():
    rows = [r for r in csv.reader(open(DATA)) if r and not r[0].startswith("#")][1:]
    cur = {}
    for oil, T, eta, g, s in rows:
        key = f"{oil}_{T}"
        cur.setdefault(key, dict(oil=int(oil), T=int(T), eta_sol=float(eta), gd=[], tau=[]))
        cur[key]["gd"].append(float(g))
        cur[key]["tau"].append(float(s))
    for c in cur.values():
        o = np.argsort(c["gd"])
        c["gd"], c["tau"] = np.array(c["gd"])[o], np.array(c["tau"])[o]
    return cur


def analyse(gd, tau):
    fits = fp.fit_family(gd, tau, keep_edge=True)
    ranked = [f for f in fits if not fp.on_edge(f)] or fits
    a_min = min(f["AICc"] for f in ranked)
    win = min(ranked, key=lambda f: f["AICc"])
    un = min(fits, key=lambda f: f["AICc"])
    flag = bool("n->0" in un["flags"] and un["tau0"] == 0.0 and win["tau0"] > 0.0)
    d = {f["model"]: f["AICc"] - a_min for f in ranked}
    return fits, ranked, win, un, flag, d


def copy_job(args):
    key, rep, gd, tau = args
    rng = np.random.default_rng([int(key[:2]), int(key[3:]), rep])
    t = tau * (1.0 + NOISE * rng.standard_normal(tau.size))
    _, _, win, _, flag, d = analyse(gd, t)
    return key, win["model"], win["tau0"], flag, d.get("HB", np.inf), d.get("CTS", np.inf)


def main():
    cur = load()
    out, curves = {}, {}
    g = np.geomspace(0.1, 1000.0, 300)
    jobs = []
    for key, c in cur.items():
        gd, tau = c["gd"], c["tau"]
        fits, ranked, win, un, flag, d = analyse(gd, tau)
        table = []
        for f in sorted(fits, key=lambda f: f["AICc"]):
            table.append(dict(model=f["model"], k=f["k"], dAICc=f["AICc"] - min(x["AICc"] for x in ranked),
                              excluded=bool(fp.on_edge(f)), rms_pct=100 * math.sqrt(f["S"] / f["N"]),
                              tau0=f["tau0"], mu_p=f["mu_p"], K=f["K"], m=f["m"], n=f["n"], flags=f["flags"]))
        close = [t for t in table if not t["excluded"] and t["dAICc"] < 2]
        _, _, win_d, _, _, d_d = analyse(gd[:-1], tau[:-1])
        byname = {f["model"]: f for f in fits}
        cts = byname["CTS"]
        out[key] = dict(oil=c["oil"], T=c["T"], eta_sol=c["eta_sol"], N=int(gd.size),
                        rate_min=float(gd[0]), rate_max=float(gd[-1]),
                        winner=win["model"], winner_tau0=win["tau0"], unscreened=un["model"],
                        unscreened_on_edge=bool(fp.on_edge(un)), flag=flag, table=table,
                        close=[t["model"] for t in close],
                        close_tau0_min=min(t["tau0"] for t in close), close_tau0_max=max(t["tau0"] for t in close),
                        dHB=d.get("HB"), dCTS=d.get("CTS"),
                        drop_last=dict(winner=win_d["model"], dHB=d_d.get("HB"), dCTS=d_d.get("CTS")),
                        HB_fit=dict(tau0=byname["HB"]["tau0"], K=byname["HB"]["K"], n=byname["HB"]["n"]),
                        CTS_fit=dict(sigma_y=cts["tau0"], gdot_c=(cts["tau0"] / cts["K"]) ** 2 if cts["K"] > 0 else None,
                                     eta_bg=cts["mu_p"]),
                        GB_fit=dict(tau0=byname["GB"]["tau0"], mu_p=byname["GB"]["mu_p"], n=byname["GB"]["n"]),
                        HC_fit=dict(tau0=byname["HC"]["tau0"], mu_p=byname["HC"]["mu_p"], m=byname["HC"]["m"]),
                        table_I=TABLE_I[key])
        curves[key] = dict(gd=gd, tau=tau, **{f"fit_{f['model']}": predict(f, g) for f in fits})
        jobs += [(key, r, gd, tau) for r in range(N_COPIES)]
    with Pool() as pool:
        res = pool.map(copy_job, jobs)
    for key in out:
        rr = [r for r in res if r[0] == key]
        out[key]["copies"] = dict(
            n=len(rr), noise=NOISE, winners=dict(Counter(r[1] for r in rr)),
            frac_HB_close=float(np.mean([r[4] < 2 for r in rr])), frac_CTS_close=float(np.mean([r[5] < 2 for r in rr])),
            frac_HB_far=float(np.mean([r[4] > 10 for r in rr])), frac_CTS_far=float(np.mean([r[5] > 10 for r in rr])),
            frac_no_yield=float(np.mean([r[2] == 0.0 for r in rr])), frac_flag=float(np.mean([r[3] for r in rr])),
            winner_tau0_p10=float(np.percentile([r[2] for r in rr], 10)),
            winner_tau0_p90=float(np.percentile([r[2] for r in rr], 90)))
    (ROOT / "results" / "emulsion_example.json").write_text(json.dumps(out, indent=1))
    np.savez(ROOT / "results" / "emulsion_example_curves.npz", g=g,
             **{f"{k}__{q}": v for k, c in curves.items() for q, v in c.items()})
    for key, o in out.items():
        print(f"{key}: winner {o['winner']} (tau0 {o['winner_tau0']:.2f}) unscreened {o['unscreened']} flag {o['flag']}"
              f"  close {o['close']} tau0 {o['close_tau0_min']:.2f}-{o['close_tau0_max']:.2f}"
              f"  dHB {o['dHB']:.1f} dCTS {o['dCTS']:.1f} | drop last: {o['drop_last']['winner']}"
              f" dHB {o['drop_last']['dHB']:.1f} dCTS {o['drop_last']['dCTS']:.1f}")
        print(f"   copies: {o['copies']['winners']} HB<2 {o['copies']['frac_HB_close']:.2f}"
              f" CTS<2 {o['copies']['frac_CTS_close']:.2f} no-yield {o['copies']['frac_no_yield']:.2f}"
              f" flag {o['copies']['frac_flag']:.2f}")
        print(f"   HB n {o['HB_fit']['n']:.3f} (Table I {o['table_I']['HB'][2]}), GB n {o['GB_fit']['n']:.3f} mu_p {o['GB_fit']['mu_p']:.3f},"
              f" CTS eta_bg {o['CTS_fit']['eta_bg']:.3f} (Table I {o['table_I']['TC'][2]}), HC m {o['HC_fit']['m']:.3f} mu_p {o['HC_fit']['mu_p']:.3f}, eta_sol {o['eta_sol']}")


if __name__ == "__main__":
    main()
