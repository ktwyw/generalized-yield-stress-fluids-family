#!/usr/bin/env python3
"""Check the numbers that the manuscript states in words (abstract,
highlights) against the archived results, and check that the generated
macros in results/latex/numbers.tex are up to date.

Bounds are checked one-sidedly; counts exactly.  Exit status 1 on any mismatch.
    python3 scripts/verify_numbers.py
"""
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
checks = []


def check(label, ok, detail):
    checks.append((label, bool(ok), detail))


def read(name):
    return list(csv.DictReader(open(RES / name)))


# 1. generated macros are current
old = (RES / "latex" / "numbers.tex").read_text()
subprocess.run([sys.executable, str(ROOT / "scripts" / "export_numbers.py")], check=True,
               capture_output=True)
check("numbers.tex regenerates unchanged", old == (RES / "latex" / "numbers.tex").read_text(), "")

# 2. sec 3.1: noise-free recovery 'to machine precision'
worst = max(float(r["max_rel_err"]) for r in read("exact_recovery.csv"))
check("sec 3.1: exact recovery to machine precision (< 1e-12)", worst < 1e-12, f"{worst:.1e}")

# 3. sec 3.2: '200 random-start fits', '39 of 40 data sets'
ms = read("multistart_5p.csv")
rel = np.array([float(r["S_multistart_min"]) / float(r["S_ours"]) - 1 for r in ms])
check("sec 3.2: 200 random starts", ms[0]["starts"] == "200", ms[0]["starts"])
check("sec 3.2: 40 data sets", len(ms) == 40, str(len(ms)))
check("sec 3.2: matches or beats in 39", int(np.sum(rel >= -1e-6)) == 39, str(int(np.sum(rel >= -1e-6))))
few = sum(int(r["starts_reaching_ours"]) <= 20 for r in ms)
check("sec 3.2: in 12 of 40 at most one start in ten reaches the minimum", few == 12, str(few))
lower = [r for r, d in zip(ms, rel) if d < -1e-6]
check("sec 3.2: the exception lies on a degenerate edge",
      all(r["multistart_best_on_degenerate_edge"] == "True" for r in lower), "")

# 4. sec 3.3 (edge-rule table): excluding edge fits roughly halves the median error of the yield stress
es = read("edge_sensitivity.csv")


def med(t, e):
    return np.median([float(r["tau0_err"]) for r in es
                      if r["truth"] == t and abs(float(r["tol"]) - e) < 1e-12])


ratio = med("5P", 0.03) / med("5P", 0.0)
check("sec 3.3: edge rule roughly halves the median tau0 error (ratio 0.4-0.6)", 0.4 <= ratio <= 0.6,
      f"{ratio:.2f}")


# 5. sec 3.6: 5P identified reliably (>= 80% picked) only with 7-8 decades and 1-2% noise
def cells(truth):
    c = defaultdict(list)
    for r in read(f"window_study_{truth}_s20.csv"):
        c[(float(r["decades"]), float(r["noise"]))].append(r["true_picked"] == "True")
    return {k: np.mean(v) for k, v in c.items()}


c5 = cells("5P")
reliable = sorted(k for k, v in c5.items() if v >= 0.8)
check("sec 3.6: 5P >= 80% picked only at 7-8 decades, noise <= 2%",
      all(D >= 7 and s <= 0.02 for D, s in reliable) and (8, 0.02) in reliable
      and (7, 0.01) in reliable, str(reliable))
cs = cells("5P-sep")
rel_s = sorted(k for k, v in cs.items() if v >= 0.8)
check("sec 3.6: separated crossovers, about one decade less (>=80% at 6 decades, <=1%)",
      (6, 0.005) in rel_s and (6, 0.01) in rel_s and min(D for D, _ in rel_s) >= 5, str(rel_s))

# 6. sec 3.6: GB recovered from four decades upward (>= 60% picked, noise <= 3%)
cg = cells("GB")
check("sec 3.6: GB picked >= 60% for >= 4 decades, noise <= 3%",
      all(cg[(D, s)] >= 0.6 for D in (4, 5, 6, 7, 8) for s in (0.005, 0.01, 0.02, 0.03)),
      f"min {min(cg[(D, s)] for D in (4, 5, 6, 7, 8) for s in (0.005, 0.01, 0.02, 0.03)):.2f}")

# 7. grid sensitivity: the one data set where random starts were lower is closed by the fine grid
g = read("grid_sensitivity.csv")
rf = [float(r["S_fine"]) / float(r["S_default"]) - 1 for r in g]
check("sec 3.2: finer grid changes S by < 1e-4 in 39 of 40 data sets",
      sum(abs(x) < 1e-4 for x in rf) == 39, f"{sum(abs(x) < 1e-4 for x in rf)}")

# 8. sec 3.6: AICc winner never loses tau0 (>50%) with 7-8 decades; ~two thirds of forced-fit failures on n -> 0
w5 = read("window_study_5P_s20.csv")
lose = lambda r, k: abs(float(r[k]) / float(r["tau0_true"]) - 1) > 0.5
wide = [r for r in w5 if float(r["decades"]) >= 7]
check("sec 3.6: winner never fails with 7-8 decades", not any(lose(r, "tau0_winner") for r in wide), "")
fails = [r for r in w5 if lose(r, "tau0_5p")]
frac = np.mean([float(r["n_5p"]) < 0.05 for r in fails])
check("sec 3.6: about two thirds of forced-fit failures have n -> 0 (0.6-0.72)", 0.6 <= frac <= 0.72, f"{frac:.2f}")

# report
# appendix B: conclusions do not depend on the scoring convention
sens = list(csv.DictReader(open(ROOT / "results" / "selection_sensitivity.csv")))
for conv in ("kmodel", "gauss"):
    sw = [r for r in sens if r["study"] == "window" and r["truth"] == "5P"]
    hi = {}
    for r in sw:
        k = (float(r["decades"]), float(r["noise"]))
        hi.setdefault(k, []).append(r[f"winner_{conv}"] == "5P")
    cells = sorted(k for k, v in hi.items() if np.mean(v) >= 0.8)
    check(f"appendix B: under '{conv}', 5P >= 80% picked only at 7-8 decades, noise <= 2%",
          all(D >= 7 and s <= 0.02 for D, s in cells), str(cells))
    wide = [r for r in sw if float(r["decades"]) >= 7]
    check(f"appendix B: under '{conv}', winner never fails with 7-8 decades",
          not any(abs(float(r[f"tau0_{conv}"]) / float(r["tau0_true"]) - 1) > 0.5 for r in wide), "")

# extended statements in words checked against the data
import json as _json
rv = {l.split("{")[1].split("}")[0][1:]: l.split("}{")[1].rstrip("}\n")
      for l in open(ROOT / "results" / "latex" / "numbers.tex") if l.startswith("\\newcommand")}
check("sec 3.4: n = 0.1 and 0.2 controls have the same number of false yield stresses",
      rv["CtrlYieldC"] == rv["CtrlYieldD"], f"{rv['CtrlYieldC']} {rv['CtrlYieldD']}")
check("sec 3.4: n = 0.1 and 0.2: rule changes nothing (no flag)",
      rv["CtrlFlagC"] == "0" and rv["CtrlFlagD"] == "0", "")
check("abstract: unscreened loss about 45%, screened about 10%",
      40 <= int(rv["FlagFiveLoseUnscreened"]) <= 50 and 8 <= int(rv["WinFiveLoseWin"]) <= 12,
      f"{rv['FlagFiveLoseUnscreened']} {rv['WinFiveLoseWin']}")
check("conclusions: flag fires in about a third of 5P window data sets (28-38%)",
      28 <= int(rv["FlagFivePct"]) <= 38, rv["FlagFivePct"])
fo = _json.loads((ROOT / "results" / "foam_example.json").read_text())
check("abstract/sec 3.7: foam selects HB with and without the rule, flag does not fire",
      fo["winner"] == "HB" and fo["unscreened_winner"] == "HB" and not fo["unscreened_on_edge"], "")
check("sec 3.7: 5P does not predict withheld series better than HB",
      fo["cv_rms_pct"]["5P"] >= fo["cv_rms_pct"]["HB"], "")
# flag maximum at 5 and 6 decades for the 5P fluid
import glob as _glob
sys.path.insert(0, str(ROOT / "scripts"))
import export_extended as _er
_rows = []
for _f in _glob.glob(str(ROOT / "results" / "archive" / "window_5P_*.csv")):
    _rows += list(csv.DictReader(open(_f)))
_byD = defaultdict(list)
for _fits in _er._groups(_rows).values():
    _byD[float(_fits[0]["decades"])].append(_er._decide(_fits)[2])
_rate = {D: np.mean(v) for D, v in _byD.items()}
_mx = max(_rate.values())
check("sec 3.6: flag rate is largest at 5 and 6 decades",
      sorted(D for D, v in _rate.items() if v == _mx) == [5.0, 6.0], str(_rate))
check("sec 3.6: separated fluid picked less often at 6 decades, 2%",
      int(rv["WinSepSixTwo"]) < int(rv["WinFiveSixTwo"]), f"{rv['WinSepSixTwo']} {rv['WinFiveSixTwo']}")
check("appendix C: benchmark: exactly one noisy miss against the random starts",
      int(rv["BenchMatchMS"]) == int(rv["BenchNoisy"]) - 1, "")

# ---- figures and conclusions: Figs. 2(c, d), 3(c, d), 5(b), conclusions
_fc = np.load(RES / "family_curves.npz")
check("sec 2.1 / Fig. 2: slope of both fluids never decreases",
      all(np.all(np.diff(_fc[k]) >= -1e-12) for k in ("slope_base", "slope_sep")), "")
check("sec 2.1: power-law term never the largest for the test fluid",
      not np.any(_fc["w_base"][2] > np.maximum(_fc["w_base"][0], _fc["w_base"][1])), "")
_ms = np.load(RES / "method_n_scan.npz")
_pm, _ps = _ms["prof_m_noisy"], _ms["prof_S_noisy"]
_gap = _pm[~np.isfinite(_ps)]
check("Fig. 3(d): profile values missing only between m = 0.29 and 0.38",
      _gap.size > 0 and _gap.min() >= 0.29 and _gap.max() <= 0.38, str(_gap))
_L = np.load(RES / "method_landscape.npz")
_top = _L["S"][-1]                                   # n = 1.2: the K -> 0 valley
_mval = float(_L["m"][np.argmin(_top)])
check("sec 2.4 / Fig. 3(c): the K -> 0 valley lies near m = 0.33", abs(_mval - 0.33) <= 0.03,
      f"{_mval:.3f}")
_im = read("imitation_map.csv")
_t3 = [r for r in _im if int(r["decades"]) == 3]
check("sec 3.4 / conclusions: the flag never fires over three decades",
      sum(r["flag"] == "True" for r in _t3) == 0, "")
_t3n = [r for r in _t3 if float(r["n"]) <= 0.15]
check("conclusions: over three decades, n <= 0.15, most are given a yield stress",
      sum(r["yield_picked"] == "True" for r in _t3n) > len(_t3n) / 2,
      f"{sum(r['yield_picked'] == 'True' for r in _t3n)}/{len(_t3n)}")
_l5 = [r for r in _im if float(r["n"]) <= 0.03 and int(r["decades"]) >= 5]
check("conclusions: the flag catches most cases on windows of five decades or more",
      sum(r["flag"] == "True" for r in _l5) > len(_l5) / 2, "")

# ---- second measured example: emulsions of Caggioni et al. (2020), Section 3.8
_em = _json.loads((ROOT / "results" / "emulsion_example.json").read_text())
_E = [_em[k] for k in ("75_20", "75_30", "75_40", "85_20", "85_30", "85_40")]
check("sec 3.8: digitized HB exponents within 0.02 of Table I of the source",
      all(abs(e["HB_fit"]["n"] - e["table_I"]["HB"][2]) <= 0.02 for e in _E), "")
check("sec 3.8: CTS background viscosity within 0.02 Pa s of Table I except 85 wt.%/20 C",
      all(abs(e["CTS_fit"]["eta_bg"] - e["table_I"]["TC"][2]) <= 0.02 for i, e in enumerate(_E) if i != 3), "")
check("sec 3.8: HB selected for exactly one curve and behind by dAICc > 8 for the other five",
      sum(e["winner"] == "HB" for e in _E) == 1 and all(e["dHB"] > 8 for e in _E if e["winner"] != "HB"), "")
check("sec 3.8: in the noisy copies HB never comes within dAICc < 2 for those five curves",
      all(e["copies"]["frac_HB_close"] == 0 for e in _E if e["winner"] != "HB"), "")
check("sec 3.8: CTS within dAICc < 2 only for 75 wt.%/20 C",
      [e["dCTS"] < 2 for e in _E] == [True, False, False, False, False, False], "")
_gbn = [e["GB_fit"]["n"] for e in _E if e["GB_fit"]["mu_p"] > 1e-6]
check("sec 3.8: free GB exponent below 1/2 for four of the five curves with mu_p > 0",
      len(_gbn) == 5 and sum(n < 0.5 for n in _gbn) == 4, str([round(n, 3) for n in _gbn]))
check("sec 3.8: HC is the most frequent winner of the noisy copies for four curves",
      sum(max(e["copies"]["winners"], key=e["copies"]["winners"].get) == "HC" for e in _E) == 4, "")
check("sec 3.8: HC and CTS viscosities fall with temperature for both emulsions",
      all(_E[i]["HC_fit"]["mu_p"] > _E[i + 1]["HC_fit"]["mu_p"] and
          _E[i]["CTS_fit"]["eta_bg"] > _E[i + 1]["CTS_fit"]["eta_bg"] for i in (0, 1, 3, 4)), "")
_t = [t for t in _em["85_30"]["table"] if t["model"] == "T0"][0]
check("sec 3.8: 85 wt.%/30 C: T0 selected, its n above the edge cutoff, flag silent",
      _em["85_30"]["winner"] == "T0" and 0.05 <= _t["n"] < 0.1 and not _em["85_30"]["flag"], f"{_t['n']:.3f}")
check("sec 3.8: the flag fires for none of the six curves", not any(e["flag"] for e in _E), "")
check("sec 3.8: dropping the 100 1/s point changes the selected member for four curves",
      sum(e["winner"] != e["drop_last"]["winner"] for e in _E) == 4, "")
_f5 = [t for t in _em["75_30"]["table"] if t["model"] == "5P"][0]
check("sec 3.8: 75 wt.%/30 C: the selected 5P fit is flagged 'n at bound'",
      _em["75_30"]["winner"] == "5P" and "n at bound" in _f5["flags"], f"n = {_f5['n']:.2f}")


def _no_bound_winner():
    """No selected fit of the synthetic studies has n on the upper bound of the search."""
    import csv as _csv, math as _math
    from collections import defaultdict as _dd
    n_bound = n_win = 0
    for f in sorted((ROOT / "results" / "archive").glob("*.csv")):
        groups = _dd(list)
        for r in _csv.DictReader(open(f)):
            groups[(r["truth"], r["decades"], r["noise"], r["seed"])].append(r)
        for fits in groups.values():
            def score(r):
                N, k, S = int(r["N"]), int(r["k"]) + 1, float(r["S"])
                return N * _math.log(S / N) + 2 * k + 2 * k * (k + 1) / (N - k - 1)
            ok = [r for r in fits if "n->0" not in r["flags"] and "n~m" not in r["flags"]] or fits
            win = min(ok, key=score)
            hi = [r for r in fits if r["model"] in ("5P", "GC", "GB", "HB") and r["n"] not in ("", "nan")
                  and float(r["n"]) >= 3.0 - 1e-6]
            n_bound += bool(hi)
            n_win += any(r is win for r in hi)
    return n_bound, n_win


_nb, _nw = _no_bound_winner()
check("sec 3.8: in the synthetic studies no selected fit has n on the upper bound", _nw == 0,
      f"{_nb} data sets with such a fit, {_nw} selected")
import csv as _csv2
_fx = list(_csv2.DictReader(open(ROOT / "results" / "fixed_n_check.csv")))
_pk = lambda W, N: sum(r["picked"] == "True" for r in _fx if int(r["decades"]) == W and int(r["points"]) == N)
check("sec 3.6: with 41 points 5P is never picked over 3 decades and in most data sets over 5 and 8",
      _pk(3, 41) == 0 and _pk(5, 41) >= 14 and _pk(8, 41) >= 14, f"{_pk(3, 41)}, {_pk(5, 41)}, {_pk(8, 41)} of 20")
check("sec 3.6: 65 points over 3 decades do not help", _pk(3, 65) == 0, f"{_pk(3, 65)} of 20")
check("sec 3.7: flow rates at 35 Pa: supported members within a factor of about 2, all members about 6",
      1.5 <= max(fo["pipe_q35"][m] for m in fo["close"]) / min(fo["pipe_q35"][m] for m in fo["close"]) <= 2.5
      and 5.0 <= max(fo["pipe_q35"].values()) / min(fo["pipe_q35"].values()) <= 6.5, "")
_rg = next(_csv2.DictReader(open(ROOT / "results" / "foam_regularized_check.csv")))
check("sec 3.7: a curve without a yield stress fits the foam within 0.01 percentage points of HB",
      0 < float(_rg["rms_reg_pct"]) - float(_rg["rms_hb_pct"]) < 0.01 and float(_rg["max_diff_pct"]) < 0.7,
      f"{float(_rg['rms_hb_pct']):.4f} {float(_rg['rms_reg_pct']):.4f}")
_fc = next(_csv2.DictReader(open(ROOT / "results" / "face_check.csv")))
check("app C: the HC member lies above the missed minimum and above the start-free 5P fit",
      float(_fc["S_hc"]) > float(_fc["S_sf"]) > float(_fc["S_ms"]), f"{float(_fc['S_hc']):.4e} {float(_fc['S_sf']):.4e} {float(_fc['S_ms']):.4e}")
check("sec 3.8: with a 5 % error scale HB and CTS differ by less than one in weighted sum of squares",
      float(rv["EmuFixedScaleMax"]) < 1.0, rv["EmuFixedScaleMax"])

for label, ok, detail in checks:
    print(f"{'OK      ' if ok else 'MISMATCH'}  {label}  {detail}")
bad = [c for c in checks if not c[1]]
print(f"{len(checks) - len(bad)}/{len(checks)} checks pass")
sys.exit(1 if bad else 0)
