#!/usr/bin/env python3
"""Write every number quoted in the manuscript as a LaTeX macro, and the tables.

Reads the archived results and writes to results/latex/:
  numbers.tex                 \\newcommand macros used in the text and captions
  table_exact.tex             exact recovery of every member (Table 2)
  table_selection.tex         model selection on 0.01-1000 1/s, 3% noise (Table 5)
  table_edge.tex              sensitivity to the edge-rule tolerance (Table 3)

Rounding: bounds quoted as "at most / within" are rounded up, "at least"
down, so that the text is never wrong in the direction it claims.
"""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "latex"
OUT.mkdir(parents=True, exist_ok=True)
macros = {}


def fmt_up(x, nd=0):
    k = 10 ** nd
    return f"{math.ceil(x * k - 1e-9) / k:.{nd}f}"


def fmt_down(x, nd=0):
    k = 10 ** nd
    return f"{math.floor(x * k + 1e-9) / k:.{nd}f}"


def sci_up(x):
    """Upper bound as a power of ten, e.g. 1.03e-13 -> 10^{-12}."""
    return f"10^{{{math.ceil(math.log10(x))}}}"


def put(name, value):
    assert name.isalpha(), name
    macros[name] = value


def read(name):
    return list(csv.DictReader(open(RES / name)))


# ------------------------------------------------------------ exact recovery
exact = read("exact_recovery.csv")
worst = max(float(r["max_rel_err"]) for r in exact)
put("ExactWorstErr", sci_up(worst))
put("ExactCases", str(len(exact)))
lines = []
for r in exact:
    lab = {"5P": "5P", "GC": "GC", "GB": "GB", "T0": "T0", "HC": "HC", "HB": "HB",
           "MB": "MB", "CTS": "CTS", "CY": "T0, $m<0$ (CY)"}[r["model"]]
    if r["model"] == "CY":
        par = r"$\eta_0 = 100$, $\lambda = 1$, $a = 2$, $n_{\rm CY} = 0.3$"
    else:
        vals = [float(r[k]) for k in ("tau0", "mu_p", "K", "m", "n")]
        names = [r"\tau_0", r"\mu_p", "K", "m", "n"]
        par = ", ".join(f"${a} = {v:g}$" for a, v in zip(names, vals))
    e = float(r["max_rel_err"])
    etex = "0" if e == 0 else f"${e:.1e}".replace("e-", r"\times 10^{-") + "}$"
    lines.append(f"{lab} & {r['k']} & {par} & {etex} \\\\")
with open(OUT / "table_exact.tex", "w", encoding="utf-8", newline="\n") as _fh:
    _fh.write("\n".join(lines) + "\n")

# ------------------------------------------------------------ multistart
ms = read("multistart_5p.csv")
put("MsSets", str(len(ms)))
_rel = [float(r["S_multistart_min"]) / float(r["S_ours"]) - 1.0 for r in ms]
_none = [x for r, x in zip(ms, _rel) if int(r["starts_reaching_ours"]) == 0]
put("MsNoneNear", str(sum(0 < x < 2e-6 for x in _none)))
put("MsLowerPct", f"{-100 * min(_rel):.2f}")
put("MsStarts", ms[0]["starts"])
put("MsSeedsPerCase", str(len(ms) // len({r["case"] for r in ms})))
rel = np.array([float(r["S_multistart_min"]) / float(r["S_ours"]) - 1.0 for r in ms])
lower = [r for r, d in zip(ms, rel) if d < -1e-6]
put("MsMatchOrBeat", str(len(ms) - len(lower)))
put("MsLower", str(len(lower)))
assert all(r["multistart_best_on_degenerate_edge"] == "True" for r in lower)
put("MsLowerPct", fmt_up(100 * max(-d for d in rel if d < -1e-6), 2))
put("MsHigherMaxPct", fmt_up(100 * rel.max(), 2))
reach = np.array([int(r["starts_reaching_ours"]) for r in ms])
starts = int(ms[0]["starts"])
put("MsNoneReached", str(int(np.sum((reach == 0) & (rel > 1e-9)))))
put("MsFewReached", str(int(np.sum(reach <= 0.1 * starts))))
put("MsReachMaxFew", str(int(0.1 * starts)))
put("MsManyReached", str(int(np.sum(reach >= 0.75 * starts))))

# ------------------------------------------------------------ method figure
m = np.load(RES / "method_n_scan.npz")
put("MethodRootNoisy", f"{float(m['roots_noisy'][0]):.3f}")
fn = m["fit_noisy"]
put("MethodNoisyM", f"{fn[3]:.2f}")
put("MethodNoisyN", f"{fn[4]:.2f}")
put("MethodNoisyTau", f"{fn[0]:.2f}")
put("MethodPoints", str(len(m["gd"])))

# ------------------------------------------------------------ degenerate example
d = np.load(RES / "degenerate_example.npz")
t0, p5 = d["t0"], d["p5"]
put("DegN", f"{t0[4]:.2f}")
put("DegTauFive", f"{p5[0]:.2f}")
put("DegDeltaAICc", f"{p5[6] - t0[6]:.1f}")
put("DegDecades", f"{float(d['decades']):g}")
put("DegNoisePct", f"{100 * float(d['noise']):g}")
g = d["gfine"]
i5 = np.argmin(abs(g - 1e-5))
put("DegTauLowRate", f"{d['tau_t0'][i5]:.1f}")
put("DegTauLowRateFive", f"{d['tau_5p'][i5]:.1f}")
put("DegRmsFive", f"{float(d['rms5']):.2f}")
put("DegRmsTzero", f"{float(d['rmst0']):.2f}")
put("DegMaxDiff", fmt_up(float(d['maxdiff']), 2))
put("DegRmsDiff", fmt_up(float(d['rmsdiff']), 2))
put("DegRuleWinner", str(d["winner_rule"]))

# ------------------------------------------------------------ selection table
sel = read("model_selection_s20.csv")
groups = defaultdict(dict)
for r in sel:
    groups[(r["true_model"], r["seed"])][r["model"]] = r
order = [("5P (m = 0.5)", "5P", "5P"), ("GB", "GB", "GB"), ("HB", "HB", "HB"),
         ("Heinz-Casson", "HC", "HC"), ("CY (eta_inf = 0)", "T0", r"T0 ($m<0$, CY)")]
lines = []
seeds_sel = None
for name, key, lab in order:
    sets = [v for (t, s), v in groups.items() if t == name]
    seeds_sel = len(sets)
    winners = Counter(min((r for r in fits.values() if r["excluded"] != "True"),
                          key=lambda r: float(r["dAICc"]))["model"] for fits in sets)
    close = sum(1 for fits in sets if key in fits and fits[key]["excluded"] != "True"
                and float(fits[key]["dAICc"]) < 2.0)
    txt = ", ".join(f"{k} {v}" for k, v in sorted(winners.items(), key=lambda x: (-x[1], x[0])))
    lines.append(f"{lab} & {winners.get(key, 0)} & {close} & {txt} \\\\")
    put({"5P": "SelFivePPicked", "GB": "SelGBPicked", "HB": "SelHBPicked",
         "HC": "SelHCPicked", "T0": "SelCYPicked"}[key], str(winners.get(key, 0)))
with open(OUT / "table_selection.tex", "w", encoding="utf-8", newline="\n") as _fh:
    _fh.write("\n".join(lines) + "\n")
put("SelSeeds", str(seeds_sel))
put("SelCloseMin", str(min(int(l.split("&")[2]) for l in lines[1:])))
put("SelFivePGC", str(Counter(min((r for r in f.values() if r["excluded"] != "True"),
                                   key=lambda r: float(r["dAICc"]))["model"]
                               for (t, s), f in groups.items() if t == "5P (m = 0.5)")["GC"]))

# ------------------------------------------------------------ window study
def cells(truth):
    rows = read(f"window_study_{truth}_s20.csv")
    c = defaultdict(list)
    for r in rows:
        c[(float(r["decades"]), float(r["noise"]))].append(r)
    return c


def picked(cell):
    return np.mean([r["true_picked"] == "True" for r in cell])


def err(cell, key="tau0_winner"):
    return np.median([abs(float(r[key]) / float(r["tau0_true"]) - 1.0) for r in cell])


W = {t: cells(t) for t in ("5P", "5P-sep", "GB")}
put("WinSeeds", str(len(next(iter(W["5P"].values())))))
c5 = W["5P"]
# 5P picked in at least 80% of data sets: 8 decades up to 2%, 7 decades up to 1%
reg = [(8, 0.005), (8, 0.01), (8, 0.02), (7, 0.005), (7, 0.01)]
put("WinFivePickMin", fmt_down(100 * min(picked(c5[k]) for k in reg)))
put("WinFivePickSix", f"{100 * min(picked(c5[(6, s)]) for s in (0.005, 0.01, 0.02)):.0f}")
put("WinFivePickSixMax", f"{100 * max(picked(c5[(6, s)]) for s in (0.005, 0.01, 0.02)):.0f}")
put("WinFivePickFiveOne", f"{100 * picked(c5[(5, 0.01)]):.0f}")
def close(cell):
    return np.mean([float(r["true_dAICc"]) < 2.0 for r in cell])
put("WinFiveCloseSixMin", fmt_down(100 * min(close(c5[(D, s)]) for D in (6, 7, 8)
                                            for s in (0.005, 0.01, 0.02, 0.03))))
put("WinFivePickFiveMax", fmt_up(100 * max(picked(c5[(D, s)]) for D in (3, 4, 5)
                                         for s in (0.02, 0.03, 0.05))))
put("WinFivePickThreeMax", fmt_up(100 * max(picked(c5[(3, s)]) for s in (0.005, 0.01, 0.02, 0.03, 0.05))))
# tau0 error of the winner
put("WinErrSixPlus", fmt_up(100 * max(err(c5[(D, s)]) for D in (6, 7, 8)
                                      for s in (0.005, 0.01, 0.02, 0.03))))
put("WinErrFourPlus", fmt_up(100 * max(err(c5[(D, s)]) for D in (4, 5, 6, 7, 8)
                                       for s in (0.005, 0.01, 0.02, 0.03, 0.05))))
put("WinErrSevenTwo", fmt_up(100 * max(err(c5[(D, s)]) for D in (7, 8)
                                       for s in (0.005, 0.01, 0.02))))
put("WinErrThreeMin", f"{100 * min(err(c5[(3, s)]) for s in (0.005, 0.01, 0.02, 0.03, 0.05)):.0f}")
put("WinErrThreeMax", f"{100 * max(err(c5[(3, s)]) for s in (0.005, 0.01, 0.02, 0.03, 0.05)):.0f}")
put("WinErrFiveFitThreeMax", fmt_up(100 * max(err(c5[(3, s)], "tau0_5p") for s in (0.03, 0.05))))
put("WinErrWinThreeHigh", f"{100 * min(err(c5[(3, s)]) for s in (0.03, 0.05)):.0f}--"
    f"{100 * max(err(c5[(3, s)]) for s in (0.03, 0.05)):.0f}")
# separated crossovers: picked in at least 85%
cs = W["5P-sep"]
reg_s = [(5, 0.005), (6, 0.005), (6, 0.01), (7, 0.005), (7, 0.01), (7, 0.02),
         (8, 0.005), (8, 0.01), (8, 0.02)]
put("WinSepPickMin", fmt_down(100 * min(picked(cs[k]) for k in reg_s)))
# GB control
cg = W["GB"]
reg_g = [(D, s) for D in (4, 5, 6, 7, 8) for s in (0.005, 0.01, 0.02, 0.03)]
put("WinGBPickMin", fmt_down(100 * min(picked(cg[k]) for k in reg_g)))
put("WinGBErrMax", fmt_up(100 * max(err(cg[k]) for k in reg_g)))
put("WinGBThreeThreeT", str(sum(r["winner"] == "T0" for r in cg[(3, 0.03)])))
put("WinGBThreeThreeErr", f"{100 * err(cg[(3, 0.03)]):.0f}")

# ------------------------------------------------------------ edge sensitivity
es = read("edge_sensitivity.csv")
tols = sorted({float(r["tol"]) for r in es})
truths = [("5P", "5P ($m = 0.5$, $n = 0.2$)"), ("GB", "GB ($n = 0.35$)"),
          ("GB-n0.1", "GB ($n = 0.1$)"), ("HB-n0.1", "HB ($n = 0.1$)")]
lines = []
for t, lab in truths:
    row = []
    for e in tols:
        sub = [r for r in es if r["truth"] == t and float(r["tol"]) == e]
        pk = np.mean([r["true_picked"] == "True" for r in sub])
        er = np.median([float(r["tau0_err"]) for r in sub])
        row.append(f"{100 * pk:.0f} / {100 * er:.0f}")
    lines.append(f"{lab} & " + " & ".join(row) + r" \\")
with open(OUT / "table_edge.tex", "w", encoding="utf-8", newline="\n") as _fh:
    _fh.write("\n".join(lines) + "\n")
put("EdgeSets", str(len({(r["truth"], r["decades"], r["noise"], r["seed"]) for r in es}) // len(truths)))


def es_stat(t, e, what):
    sub = [r for r in es if r["truth"] == t and abs(float(r["tol"]) - e) < 1e-12]
    if what == "pick":
        return 100 * np.mean([r["true_picked"] == "True" for r in sub])
    return 100 * np.median([float(r["tau0_err"]) for r in sub])


put("EdgeFivePickNone", f"{es_stat('5P', 0.0, 'pick'):.0f}")
put("EdgeFiveErrNone", f"{es_stat('5P', 0.0, 'err'):.0f}")
put("EdgeFivePickDef", f"{es_stat('5P', 0.03, 'pick'):.0f}")
put("EdgeFiveErrDef", f"{es_stat('5P', 0.03, 'err'):.0f}")
put("EdgeLowNPickBig", f"{es_stat('GB-n0.1', 0.1, 'pick'):.0f}")
put("EdgeLowNHBPickBig", f"{es_stat('HB-n0.1', 0.1, 'pick'):.0f}")
put("EdgeLowNPickDef", f"{es_stat('GB-n0.1', 0.03, 'pick'):.0f}")
put("EdgeLowNPickNone", f"{es_stat('GB-n0.1', 0.0, 'pick'):.0f}")

# share of data sets in which the true model's own fit lies on an edge and is excluded
for key, tr in (("Five", "5P"), ("FiveSep", "5P-sep")):
    rows = read(f"window_study_{tr}_s20.csv")
    put(f"Win{key}ExclPct", f"{round(100 * np.mean([r['true_excluded'] == 'True' for r in rows])):d}")
    put(f"Win{key}ExclN", str(sum(r["true_excluded"] == "True" for r in rows)))
    put(f"Win{key}Total", str(len(rows)))
assert all(r["true_excluded"] == "False" for r in read("window_study_GB_s20.csv"))

# share of data sets in which the yield stress is lost (error > 50%): AICc winner vs forced 5P fit
def _lose(rows, key):
    return [abs(float(r[key]) / float(r["tau0_true"]) - 1.0) > 0.5 for r in rows]


for key, tr in (("Five", "5P"), ("FiveSep", "5P-sep")):
    rows = read(f"window_study_{tr}_s20.csv")
    put(f"Win{key}LoseWin", f"{round(100 * np.mean(_lose(rows, 'tau0_winner'))):d}")
    put(f"Win{key}LoseFit", f"{round(100 * np.mean(_lose(rows, 'tau0_5p'))):d}")
rows = [r for r in read("window_study_5P_s20.csv") if float(r["decades"]) >= 7]
cells = {}
for r in rows:
    cells.setdefault((float(r["decades"]), float(r["noise"])), []).append(r)
win7 = max(np.mean(_lose(c, "tau0_winner")) for c in cells.values())
fit8 = [np.mean(_lose(c, "tau0_5p")) for (D, s), c in cells.items() if D == 8 and s >= 0.02]
put("WinLoseWinSevenMax", f"{round(100 * win7):d}")
put("WinLoseFitEightMin", f"{round(100 * min(fit8)):d}")
put("WinLoseFitEightMax", f"{round(100 * max(fit8)):d}")

# ------------------------------------------------------------ grid sensitivity and timing
g = read("grid_sensitivity.csv")
rc = [float(r["S_coarse"]) / float(r["S_default"]) - 1 for r in g]
rf = [float(r["S_fine"]) / float(r["S_default"]) - 1 for r in g]
put("GridSets", str(len(g)))
put("GridFineSame", str(sum(abs(x) < 1e-4 for x in rf)))
put("GridFineGainPct", fmt_up(-min(rf) * 100, 2))
put("GridCoarseMiss", str(sum(x > 1e-4 for x in rc)))
put("GridCoarseMaxPct", fmt_up(max(rc) * 100, 2))
ms = read("multistart_5p.csv")
low = [r for r in ms if r["multistart_lower"] == "True"]
assert len(low) == 1
gl = [r for r in g if r["case"] == low[0]["case"] and int(r["seed"]) == int(low[0]["seed"])]
assert len(gl) == 1 and abs(float(gl[0]["S_fine"]) / float(low[0]["S_multistart_min"]) - 1) < 1e-4
t = read("timing.csv")[0]
put("TimeFiveP", fmt_up(float(t["fit_5p_s"]), 1))
put("TimeFamily", fmt_up(float(t["fit_family_s"]), 1))
put("TimeMultistart", fmt_up(float(t["multistart_200_s"]), 1))

# ------------------------------------------------------------ scoring sensitivity
# results/selection_sensitivity.csv (scripts/rescore.py): the same fits ranked
# under AICc with k (earlier convention), AICc with k + 1 (used) and the full
# Gaussian relative-noise likelihood with k + 1 (evaluated at the fitted values)
sens = read("selection_sensitivity.csv")
for study, tag in (("window", "Win"), ("select", "Sel")):
    sub = [r for r in sens if r["study"] == study]
    put(f"Sens{tag}N", str(len(sub)))
    put(f"Sens{tag}DiffK", str(sum(r["winner_kmodel"] != r["winner_k1"] for r in sub)))
    put(f"Sens{tag}DiffGauss", str(sum(r["winner_k1"] != r["winner_gauss"] for r in sub)))
    put(f"Sens{tag}CloseDiffGauss", str(sum(r["close_k1"] != r["close_gauss"] for r in sub)))
win = [r for r in sens if r["study"] == "window"]
cells = {}
for r in win:
    key = (r["truth"], r["decades"], r["noise"])
    tm = {"5P": "5P", "5P-sep": "5P", "GB": "GB"}[r["truth"]]
    c = cells.setdefault(key, [0, 0, 0])
    c[0] += r["winner_k1"] == tm
    c[1] += r["winner_gauss"] == tm
    c[2] += 1
dmax = max(abs(a - b) / n for a, b, n in cells.values())
put("SensWinCellMaxPct", fmt_up(100 * dmax))
put("SensWinDiffGaussPct", fmt_up(100 * sum(r["winner_k1"] != r["winner_gauss"] for r in win) / len(win), 1))

# ------------------------------------------------------------ zero yield stresses behind Fig. 7 cells
def _cell(truth, D, s):
    return [r for r in read(f"window_study_{truth}_s20.csv")
            if float(r["decades"]) == D and float(r["noise"]) == s]
_c3 = _cell("5P", 3.0, 0.03)
_c5 = _cell("5P", 3.0, 0.05)
put("WinForcedZeroThreeThree", str(sum(abs(float(r["tau0_5p"])) < 1e-9 for r in _c3)))
put("WinForcedZeroThreeFive", str(sum(abs(float(r["tau0_5p"])) < 1e-9 for r in _c5)))
_g = _cell("GB", 3.0, 0.03)
put("WinCellN", str(len(_g)))

# ------------------------------------------------------------ extended macros and tables
import export_extended  # noqa: E402
export_extended.run(put, read, fmt_up, fmt_down, RES, OUT)

# ------------------------------------------------------------ write
body = ["% generated by scripts/export_numbers.py - do not edit"]
body += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
with open(OUT / "numbers.tex", "w", encoding="utf-8", newline="\n") as _fh:
    _fh.write("\n".join(body) + "\n")
print(f"{len(macros)} macros and tables written to {OUT}")
for k, v in sorted(macros.items()):
    print(f"  {k:<24} {v}")
