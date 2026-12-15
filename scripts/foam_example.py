#!/usr/bin/env python3
"""Measured example: local flow curve of an aqueous foam.

Data: 152 local (shear rate, stress) points digitized from Fig. 3b of
Ovarlez, Krishan & Cohen-Addad, EPL 91, 68005 (2010), as archived with the
HB centenary review (data/external/foam_sles_fig3b_digitized.csv; the marker
shape identifies one of seven acquisition series).  Plot-derived values, not
raw measurements.

1. Every member is fitted start-free to all points; members are ranked by
   AICc (k + 1) with and without the edge rule.
3. Pipe flow: for each member, the apparent wall shear rate 4Q/(pi R^3) of
   steady laminar flow in a tube as a function of the wall shear stress,
   from the Rabinowitsch-Mooney integral, and the wall stress (proportional to
   the pressure gradient) needed for a given flow rate.
2. Leave one series out: every member is fitted to the other six series and
   predicts the withheld one; the relative root-mean-square prediction error
   is averaged over the seven folds.  The member selected by AICc on the six
   series is recorded too.
Writes results/foam_example.json and results/foam_example_curves.npz.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fivep_fit as fp  # noqa: E402
from archive_fits import predict  # noqa: E402

DATA = ROOT / "data" / "external" / "foam_sles_fig3b_digitized.csv"


def load():
    rows = list(csv.DictReader(open(DATA)))
    gd = np.array([float(r["shear_rate_s_inv"]) for r in rows])
    tau = np.array([float(r["stress_Pa"]) for r in rows])
    grp = np.array([r["group"] for r in rows])
    o = np.argsort(gd)
    return gd[o], tau[o], grp[o]


def family(gd, tau):
    fits = fp.fit_family(gd, tau, keep_edge=True)
    ranked = [f for f in fits if not fp.on_edge(f)] or fits
    a_min = min(f["AICc"] for f in ranked)
    a_all = min(f["AICc"] for f in fits)
    return fits, ranked, a_min, a_all


def pipe_flow(f, tw):
    """Apparent wall shear rate 4Q/(pi R^3) at the wall stresses tw (yieldfamily.analysis.pipe_flow)."""
    from yieldfamily.analysis import pipe_flow as _pf
    return _pf(f, tw)


def main():
    gd, tau, grp = load()
    fits, ranked, a_min, a_all = family(gd, tau)
    win = min(ranked, key=lambda f: f["AICc"])
    unscreened = min(fits, key=lambda f: f["AICc"])
    table = []
    for f in sorted(fits, key=lambda f: f["AICc"]):
        table.append(dict(model=f["model"], k=f["k"], dAICc=f["AICc"] - a_min,
                          excluded=fp.on_edge(f), rms_pct=100 * math.sqrt(f["S"] / f["N"]),
                          tau0=f["tau0"], mu_p=f["mu_p"], K=f["K"], m=f["m"], n=f["n"],
                          flags=f["flags"]))
    # leave one series out
    groups = sorted(set(grp))
    cv = {f["model"]: [] for f in fits}
    cv_sel, sel_names = [], []
    for g in groups:
        tr, te = grp != g, grp == g
        f_tr, r_tr, a_tr, _ = family(gd[tr], tau[tr])
        w = min(r_tr, key=lambda f: f["AICc"])
        sel_names.append(w["model"])
        for f in f_tr:
            e = predict(f, gd[te]) / tau[te] - 1.0
            cv[f["model"]].append(float(np.sqrt(np.mean(e ** 2))))
            if f is w:
                cv_sel.append(float(np.sqrt(np.mean(e ** 2))))
    out = dict(
        N=int(gd.size), series=len(groups), rate_min=float(gd.min()), rate_max=float(gd.max()),
        stress_min=float(tau.min()), stress_max=float(tau.max()),
        winner=win["model"], winner_tau0=win["tau0"], unscreened_winner=unscreened["model"],
        unscreened_on_edge=fp.on_edge(unscreened), table=table,
        cv_rms_pct={k: 100 * float(np.mean(v)) for k, v in cv.items()},
        cv_selected_rms_pct=100 * float(np.mean(cv_sel)), cv_selected=sel_names,
        close=[t["model"] for t in table if not t["excluded"] and t["dAICc"] < 2],
        tau0_close=[t["tau0"] for t in table if not t["excluded"] and t["dAICc"] < 2])
    (ROOT / "results" / "foam_example.json").write_text(json.dumps(out, indent=1))
    g = np.geomspace(1e-3, 100, 400)
    tw = np.linspace(26.0, 140.0, 571)
    pipe = {f["model"]: pipe_flow(f, tw) for f in fits if f["model"] in ("HB", "GC", "HC", "T0")}
    # wall stress needed for a given apparent wall shear rate, relative to HB
    ga = np.geomspace(1e-3, 30.0, 300)
    tw_at = {k: np.interp(ga, v, tw) for k, v in pipe.items()}
    rel = {k: 100 * (tw_at[k] / tw_at["HB"] - 1) for k in pipe}
    out["pipe_rel_at_low"] = {k: float(np.interp(1e-2, ga, v)) for k, v in rel.items()}
    out["pipe_rel_at_high"] = {k: float(np.interp(10.0, ga, v)) for k, v in rel.items()}
    mid = (ga >= 0.1) & (ga <= 10.0)
    out["pipe_rel_max_mid"] = {k: float(np.max(np.abs(v[mid]))) for k, v in rel.items()}
    q35 = {k: float(np.interp(35.0, tw, v)) for k, v in pipe.items()}
    out["pipe_q35"] = q35
    (ROOT / "results" / "foam_example.json").write_text(json.dumps(out, indent=1))
    np.savez(ROOT / "results" / "foam_example_curves.npz", gd=gd, tau=tau, grp=grp, g=g,
             tw=tw, ga=ga, **{f["model"]: predict(f, g) for f in fits},
             **{f"pipe_{k}": v for k, v in pipe.items()},
             **{f"rel_{k}": v for k, v in rel.items()})
    print("wall stress for 4Q/piR^3 = 0.01 1/s, relative to HB (%):", out["pipe_rel_at_low"])
    print("at 10 1/s:", out["pipe_rel_at_high"], " max for 0.1-10 1/s:", out["pipe_rel_max_mid"])
    for t in table:
        print(f"{t['model']:<4} k={t['k']}  dAICc {t['dAICc']:8.2f}  {'EXCL' if t['excluded'] else '    '}"
              f"  rms {t['rms_pct']:.2f}%  tau0 {t['tau0']:.2f}  m {t['m']:.3f}  n {t['n']:.3f}"
              f"  {t['flags']}  CV {out['cv_rms_pct'][t['model']]:.2f}%")
    print("winner", win["model"], "unscreened", unscreened["model"], "close", out["close"],
          "CV selected", round(out["cv_selected_rms_pct"], 2), sel_names)


if __name__ == "__main__":
    main()
