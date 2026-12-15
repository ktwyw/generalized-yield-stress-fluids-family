"""Extended macros and tables for controls, likelihood refits, benchmarks and measured examples.

Imported at the end of export_numbers.py, before the macros are written:
uses its put(), read(), fmt_up() and fmt_down().  Reads
  results/archive/controls.csv            no-yield and generic-HC controls
  results/archive/window_*.csv            stored fits of the identifiability study
  results/likelihood_refit_*.csv          refits under the noise generator's likelihood
  results/boundary_benchmark.csv          independent optimizers on difficult cases
  results/multistart_5p.csv               random-start comparison
  results/foam_example.json               measured example
  results/emulsion_example.json           second measured example (emulsions)
and writes results/latex/table_controls.tex, results/latex/table_emulsion.tex
and two rows appended to table_selection.tex.
"""
import csv
import glob
import json
import math
from collections import Counter, defaultdict

import numpy as np


def _aicc(r):
    N, kk, S = int(r["N"]), int(r["k"]) + 1, float(r["S"])
    return N * math.log(S / N) + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1)


def _edge(r):
    return ("n->0" in r["flags"]) or ("n~m" in r["flags"])


def _tau0(r):
    return float(r["tau0"]) if r["tau0"] not in ("", "nan") else 0.0


def _groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["truth"], r["decades"], r["noise"], r["seed"])].append(r)
    return g


def _decide(fits):
    """Unscreened winner, screened winner, and the ambiguity flag: the best fit
    overall is a no-yield fit on the edge n -> 0, while the edge rule selects a
    member with a positive yield stress."""
    un = min(fits, key=_aicc)
    ok = [f for f in fits if not _edge(f)] or fits
    scr = min(ok, key=_aicc)
    flag = ("n->0" in un["flags"]) and _tau0(un) == 0.0 and _tau0(scr) > 0.0
    return un, scr, flag


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run(put, read, fmt_up, fmt_down, RES, OUT):
    # ---------------------------------------------------------------- controls
    rows = list(csv.DictReader(open(RES / "archive" / "controls.csv")))
    g = _groups(rows)
    by = defaultdict(list)
    for (t, D, s, seed), fits in g.items():
        by[t].append(_decide(fits))
    labels = {"T0-n0.03": 0.03, "T0-n0.06": 0.06, "T0-n0.1": 0.1, "T0-n0.2": 0.2,
              "T0-n0.45": 0.45}
    lines = []
    for t, nn in labels.items():
        v = by[t]
        tau_low = ((0.1 * 0.01) ** 0.5 + 0.01 ** nn) ** 2       # true stress at 0.01 1/s
        cu = Counter(u["model"] + ("$^*$" if _edge(u) else "") for u, s, f in v)
        cs = Counter(s["model"] for u, s, f in v)
        yterm = [s for u, s, f in v if s["model"] != "T0"]       # member with a yield term
        rel = [100 * _tau0(s) / tau_low for s in yterm]
        nflag = sum(f for u, s, f in v)
        unflagged = sum(1 for u, s, f in v if s["model"] != "T0" and not f)

        def fmt(c):
            return ", ".join(f"{k} {n}" for k, n in sorted(c.items(), key=lambda x: (-x[1], x[0])))
        rel_txt = f"{np.median(rel):.0f} / {fmt_up(max(rel))}" if rel else "--"
        lines.append(f"${nn:g}$ & {fmt(cu)} & {fmt(cs)} & {len(yterm)} & {rel_txt} & {nflag} \\\\")
        tag = {"T0-n0.03": "A", "T0-n0.06": "B", "T0-n0.1": "C", "T0-n0.2": "D",
               "T0-n0.45": "E"}[t]
        put(f"CtrlYield{tag}", str(len(yterm)))
        put(f"CtrlFlag{tag}", str(nflag))
        put(f"CtrlYieldUnflagged{tag}", str(unflagged))
        if rel:
            put(f"CtrlRelMed{tag}", f"{np.median(rel):.0f}")
            put(f"CtrlRelMax{tag}", fmt_up(max(rel)))
    with open(OUT / "table_controls.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    put("CtrlSeeds", str(len(by["T0-n0.03"])))
    # generic HC control, as rows of Tables 4 and 5
    v = by["HC-m0.7"]
    cs = Counter(s["model"] for u, s, f in v)
    close = 0
    for (t, D, s, seed), fits in g.items():
        if t != "HC-m0.7":
            continue
        ok = [f for f in fits if not _edge(f)] or fits
        amin = min(_aicc(f) for f in ok)
        close += any(f["model"] == "HC" and _aicc(f) - amin < 2 for f in ok)
    txt = ", ".join(f"{k} {n}" for k, n in sorted(cs.items(), key=lambda x: (-x[1], x[0])))
    with open(OUT / "table_selection.tex", "a", encoding="utf-8", newline="\n") as fh:
        fh.write("\\midrule\n")
        fh.write(f"HC, $m = 0.7$ & {cs.get('HC', 0)} & {close} & {txt} \\\\\n")
    put("CtrlHCPicked", str(cs.get("HC", 0)))
    put("CtrlHCCTS", str(cs.get("CTS", 0)))
    put("CtrlHCClose", str(close))
    e = [abs(_tau0(s) / 5.0 - 1) for u, s, f in v]
    put("CtrlHCErrMax", fmt_up(100 * max(e), 0))

    # ------------------------------------------------- ambiguity flag in the maps
    for truth, tag in (("5P", "Five"), ("5P-sep", "Sep"), ("GB", "GB")):
        rows = []
        for f in glob.glob(str(RES / "archive" / f"window_{truth}_*.csv")):
            rows += list(csv.DictReader(open(f)))
        dec = [_decide(fits) for fits in _groups(rows).values()]
        n = len(dec)
        pct = 100 * sum(x[2] for x in dec) / n
        put(f"Flag{tag}Pct", f"{pct:.1f}" if 0 < pct < 1 else f"{pct:.0f}")   # 0.3, not 0, for 2 of 600
        lose_un = sum(abs(_tau0(x[0]) / 5.0 - 1) > 0.5 for x in dec)
        put(f"Flag{tag}LoseUnscreened", f"{100 * lose_un / n:.0f}")
    # per width for the 5P fluid
    rows = []
    for f in glob.glob(str(RES / "archive" / "window_5P_*.csv")):
        rows += list(csv.DictReader(open(f)))
    byD = defaultdict(list)
    for fits in _groups(rows).values():
        byD[float(fits[0]["decades"])].append(_decide(fits)[2])
    put("FlagFiveEight", f"{100 * np.mean(byD[8.0]):.0f}")
    put("FlagFiveThree", f"{100 * np.mean(byD[3.0]):.0f}")
    put("FlagFiveMax", f"{100 * max(np.mean(v) for v in byD.values()):.0f}")

    # ------------------------------------------------- likelihood-matched refit
    L = []
    for f in sorted(glob.glob(str(RES / "likelihood_refit_window_*.csv"))):
        L += list(csv.DictReader(open(f)))
    put("LikWinN", str(len(L)))
    d = sum(r["winner_k1"] != r["winner_L"] for r in L)
    put("LikWinDiff", str(d))
    put("LikWinDiffPct", f"{100 * d / len(L):.1f}")
    Ls = list(csv.DictReader(open(RES / "likelihood_refit_select.csv")))
    put("LikSelDiff", str(sum(r["winner_k1"] != r["winner_L"] for r in Ls)))
    Lc = list(csv.DictReader(open(RES / "likelihood_refit_controls.csv")))
    put("LikCtrlDiff", str(sum(r["winner_k1"] != r["winner_L"] for r in Lc)))
    put("LikCtrlN", str(len(Lc)))
    put("LikCheck", f"10^{{{math.ceil(math.log10(max(float(r['S_check']) for r in L + Ls + Lc)))}}}")
    five = [r for r in L if r["truth"] == "5P"]

    def lose(rs, key):
        return 100 * np.mean([abs(float(r[key]) / float(r["tau0_true"]) - 1) > 0.5 for r in rs])
    put("LikFiveLoseWin", f"{lose(five, 'tau0_L'):.0f}")
    put("LikFiveLoseFit", f"{lose(five, 'tau0_5p_L'):.0f}")
    cells = defaultdict(lambda: [[], []])
    for r in L:
        tm = "GB" if r["truth"] == "GB" else "5P"
        c = cells[(r["truth"], r["decades"], r["noise"])]
        c[0].append(r["winner_k1"] == tm)
        c[1].append(r["winner_L"] == tm)
    put("LikCellMaxPct", fmt_up(max(100 * abs(np.mean(a) - np.mean(b)) for a, b in cells.values())))

    # ------------------------------------------------- independent optimizers
    B = read("boundary_benchmark.csv")
    nf = [r for r in B if float(r["noise"]) == 0.0]
    nz = [r for r in B if float(r["noise"]) > 0.0]
    put("BenchCases", str(len(nf)))
    put("BenchNoisy", str(len(nz)))
    put("BenchExact", f"10^{{{math.ceil(math.log10(max(float(r['S_sf']) for r in nf)))}}}")
    tol = 1e-6
    put("BenchMatchMS", str(sum(float(r["S_sf"]) <= float(r["S_ms"]) * (1 + tol) for r in nz)))
    put("BenchMatchDE", str(sum(float(r["S_sf"]) <= float(r["S_de"]) * (1 + tol) for r in nz)))
    put("BenchDEWorse", str(sum(float(r["S_de"]) > float(r["S_sf"]) * 1.01 for r in nz)))
    miss = [r for r in nz if float(r["S_sf"]) > float(r["S_ms"]) * (1 + tol)]
    assert len(miss) == 1
    m = miss[0]
    fc_ = next(csv.DictReader(open(RES / "face_check.csv")))
    assert fc_["case"] == m["case"] and fc_["seed"] == m["seed"]
    put("BenchMissHCPct", f"{100 * (float(fc_['S_hc']) / float(fc_['S_ms']) - 1):.1f}")
    assert float(fc_["S_hc"]) > float(fc_["S_sf"])
    put("BenchMissPct", f"{100 * (float(m['S_sf']) / float(m['S_ms']) - 1):.1f}")
    put("BenchMissTauPct", fmt_up(100 * abs(float(m["tau0_sf"]) / float(m["tau0_ms"]) - 1), 2))
    put("BenchMissN", f"{float(m['n_ms']):.2f}")
    put("BenchMissK", f"{float(m['K_ms']):.0e}".replace("e-", r"\times10^{-") + "}")
    put("BenchTimeDE", f"{np.mean([float(r['t_de']) for r in B]):.1f}")

    # ------------------------------------------------- multistart, pooled
    ms = read("multistart_5p.csv")
    succ = sum(int(r["starts_reaching_ours"]) for r in ms)
    tot = sum(int(r["starts"]) for r in ms)
    put("MsPooledSucc", f"{succ:,}".replace(",", "{,}"))
    put("MsPooledTot", f"{tot:,}".replace(",", "{,}"))
    put("MsPooledPct", f"{100 * succ / tot:.0f}")
    put("MsManyPlus", str(sum(int(r["starts_reaching_ours"]) >= 150 for r in ms)))

    # ------------------------------------------------- raw counts behind Fig. 7
    for truth, tag in (("5P", "Five"), ("5P-sep", "Sep")):
        w = read(f"window_study_{truth}_s20.csv")
        n = len(w)
        bad_w = [r for r in w if abs(float(r["tau0_winner"]) / 5 - 1) > 0.5]
        bad_f = [r for r in w if abs(float(r["tau0_5p"]) / 5 - 1) > 0.5]
        put(f"Raw{tag}LoseWin", str(len(bad_w)))
        put(f"Raw{tag}LoseFit", str(len(bad_f)))
        put(f"Raw{tag}N", str(n))
        put(f"Raw{tag}FitZero", str(sum(abs(float(r["tau0_5p"])) < 1e-9 for r in bad_f)))
        put(f"Raw{tag}FitOver", str(sum(float(r["tau0_5p"]) > 7.5 for r in bad_f)))
        put(f"Raw{tag}WinZero", str(sum(abs(float(r["tau0_winner"])) < 1e-9 for r in bad_w)))
        put(f"Raw{tag}WinOver", str(sum(float(r["tau0_winner"]) > 7.5 for r in bad_w)))
        if truth == "5P":
            edge_n = sum(float(r["n_5p"]) < 0.05 for r in bad_f)
            put("RawFiveFitEdge", str(edge_n))
    lo, hi = wilson(16, 20)
    put("WilsonLo", f"{100 * lo:.0f}")
    put("WilsonHi", f"{100 * hi:.0f}")

    # ------------------------------------------------- crossover rates, Eq. (6)
    t0, K, m, n = 5.0, 1.0, 0.5, 0.2
    put("XoverK", f"{(t0 ** m / K) ** (1 / n):.0f}")
    for mu, tag in ((0.1, "Base"), (0.01, "Sep")):
        put(f"XoverMu{tag}", f"{t0 / mu:.0f}")
        put(f"XoverMuK{tag}", f"{(mu ** m / K) ** (1 / (n - m)):,.0f}".replace(",", "{,}"))
    put("XoverSepDecades", f"{math.log10((0.01 ** m / K) ** (1 / (n - m)) / (t0 ** m / K) ** (1 / n)):.1f}")

    # ------------------------------------------------- negative branch of T0
    rows = []
    for f in glob.glob(str(RES / "archive" / "*.csv")):
        rows += list(csv.DictReader(open(f)))
    neg = [r for r in rows if r["model"] == "T0" and float(r["m"]) < 0]
    put("NegFits", str(len(neg)))
    put("NegNcyMin", fmt_down(min(float(r["n"]) / float(r["m"]) for r in neg), 2))

    # ------------------------------------------------- measured example
    fo = json.loads((RES / "foam_example.json").read_text())
    put("FoamN", str(fo["N"]))
    put("FoamSeries", str(fo["series"]))
    put("FoamRateMin", f"{fo['rate_min']:.3f}")
    put("FoamRateMax", f"{fo['rate_max']:.0f}")
    put("FoamStressMin", f"{fo['stress_min']:.0f}")
    put("FoamStressMax", f"{fo['stress_max']:.0f}")
    tab = {t["model"]: t for t in fo["table"]}
    assert fo["winner"] == "HB" and fo["unscreened_winner"] == "HB"
    put("FoamTauHB", f"{tab['HB']['tau0']:.1f}")
    put("FoamNHB", f"{tab['HB']['n']:.2f}")
    put("FoamTauGC", f"{tab['GC']['tau0']:.1f}")
    put("FoamMGC", f"{tab['GC']['m']:.2f}")
    put("FoamDGC", f"{tab['GC']['dAICc']:.1f}")
    put("FoamTauHC", f"{tab['HC']['tau0']:.1f}")
    put("FoamDHC", f"{tab['HC']['dAICc']:.1f}")
    put("FoamDFive", f"{tab['5P']['dAICc']:.1f}")
    put("FoamDTzero", f"{tab['T0']['dAICc']:.1f}")
    put("FoamNTzero", f"{tab['T0']['n']:.2f}")
    put("FoamRmsHB", f"{tab['HB']['rms_pct']:.1f}")
    put("FoamCvHB", f"{fo['cv_rms_pct']['HB']:.2f}")
    put("FoamCvFive", f"{fo['cv_rms_pct']['5P']:.2f}")
    put("FoamCvSel", str(sum(s == "HB" for s in fo["cv_selected"])))
    spread = (tab["GC"]["tau0"] / tab["HB"]["tau0"] - 1) * 100
    put("FoamSpreadPct", f"{spread:.0f}")

    # ------------------------------------------------- Fig. 2(b) and two map cells
    g = 1e4
    eta = (5.0 ** 0.5 + (0.1 * g) ** 0.5 + g ** 0.2) ** 2 / g
    put("FigTwoViscPct", f"{100 * (eta / 0.1 - 1):.0f}")
    for truth, tag in (("5P", "Five"), ("5P-sep", "Sep")):
        w = [r for r in read(f"window_study_{truth}_s20.csv")
             if float(r["decades"]) == 6 and float(r["noise"]) == 0.02]
        put(f"Win{tag}SixTwo", f"{100 * np.mean([r['true_picked'] == 'True' for r in w]):.0f}")
    # pipe flow predicted by the members for the foam
    lo = fo["pipe_rel_at_low"]
    put("FoamPipeLowTzero", f"{-lo['T0']:.1f}")
    put("FoamPipeLowGC", f"{lo['GC']:.1f}")
    put("FoamPipeMidMax", fmt_up(max(fo["pipe_rel_max_mid"].values()), 1))
    q = fo["pipe_q35"]
    put("FoamPipeRatio", f"{max(q.values()) / min(q.values()):.0f}")
    qs = [q[m] for m in fo["close"]]
    put("FoamPipeRatioClose", f"{max(qs) / min(qs):.0f}")
    put("FoamPipeRatioYield", f"{max(q[m] for m in q if m != 'T0') / min(q[m] for m in q if m != 'T0'):.0f}")
    # a curve without a yield stress outside the family (scripts/foam_regularized_check.py)
    rg = next(csv.DictReader(open(RES / "foam_regularized_check.csv")))
    put("FoamRegRmsHB", f"{float(rg['rms_hb_pct']):.3f}")
    put("FoamRegRms", f"{float(rg['rms_reg_pct']):.3f}")
    put("FoamRegMaxPct", fmt_up(float(rg["max_diff_pct"]), 1))
    put("FoamRegVisc", f"{float(rg['eta0']) / 1e3:.1f}\\times10^{3}")
    # ------------------------------------------------- fixed number of points (Sec. 3.6)
    fx = list(csv.DictReader(open(RES / "fixed_n_check.csv")))
    def _fx(W, N):
        sub = [r for r in fx if int(r["decades"]) == W and int(r["points"]) == N]
        assert len(sub) == 20
        return sum(r["picked"] == "True" for r in sub)
    put("FixNThree", str(_fx(3, 41)))
    put("FixNFive", str(_fx(5, 41)))
    put("FixNEight", str(_fx(8, 41)))
    put("FixNThreeDense", str(_fx(3, 65)))
    # the same fluid and noise in the window study, where a window of W decades holds 8 W + 1 rates
    wm = read("window_study_5P_s20.csv")
    def _map(W):
        sub = [r for r in wm if float(r["decades"]) == W and float(r["noise"]) == 0.01]
        assert len(sub) == 20
        return sum(r["true_picked"] == "True" for r in sub)
    put("MapOneThree", str(_map(3)))
    put("MapOneFive", str(_map(5)))
    put("MapOneEight", str(_map(8)))

    # ------------------------------------------------- Fig. 2(c, d): shares of the terms
    fc = np.load(RES / "family_curves.npz")
    put("TermPowMaxBase", fmt_up(100 * fc["w_base"][2].max(), 0))
    put("TermPowMaxSep", fmt_up(100 * fc["w_sep"][2].max(), 0))

    # ------------------------------------------------- Fig. 5(b): fluids without a yield stress
    im = list(csv.DictReader(open(RES / "imitation_map.csv")))
    T = lambda s: s == "True"  # noqa: E731
    put("ImitSets", str(len(im)))
    put("ImitSeeds", str(len({r["seed"] for r in im})))
    low = [r for r in im if float(r["n"]) <= 0.03 and int(r["decades"]) >= 5]
    put("ImitLowN", str(len(low)))
    put("ImitLowNYield", str(sum(T(r["yield_picked"]) for r in low)))
    put("ImitLowNFlag", str(sum(T(r["flag"]) for r in low)))
    put("ImitLowNTau", f"{np.median([float(r['tau0_pct_lowest']) for r in low]):.0f}")
    high = [r for r in im if float(r["n"]) >= 0.1 and int(r["decades"]) >= 5]
    put("ImitHighNN", str(len(high)))
    put("ImitHighNTzero", str(sum(r["winner"] == "T0" for r in high)))
    put("ImitHighNTauMax", fmt_up(max(float(r["tau0_pct_lowest"]) for r in high), 0))
    three = [r for r in im if int(r["decades"]) == 3]
    put("ImitThreeN", str(len(three)))
    put("ImitThreeYield", str(sum(T(r["yield_picked"]) for r in three)))
    put("ImitThreeFlag", str(sum(T(r["flag"]) for r in three)))
    med3 = [np.median([float(r["tau0_pct_lowest"]) for r in three if float(r["n"]) == n])
            for n in sorted({float(r["n"]) for r in three}) if n <= 0.15]
    put("ImitThreeTauMin", fmt_down(min(med3), 0))
    four = [r for r in im if int(r["decades"]) == 4]
    put("ImitFourFlag", str(sum(T(r["flag"]) for r in four)))

    # ------------------------------------------------- second measured example: emulsions
    em = json.loads((RES / "emulsion_example.json").read_text())
    keys = ["75_20", "75_30", "75_40", "85_20", "85_30", "85_40"]
    E = [em[k] for k in keys]
    put("EmuCurves", str(len(E)))
    put("EmuPoints", str(E[0]["N"]))
    put("EmuEtaRatio", f"{max(e['eta_sol'] for e in E) / min(e['eta_sol'] for e in E):.0f}")
    put("EmuCopies", str(E[0]["copies"]["n"]))
    put("EmuNoisePct", f"{100 * E[0]['copies']['noise']:.1f}")
    put("EmuHBnDiff", fmt_up(max(abs(e["HB_fit"]["n"] - e["table_I"]["HB"][2]) for e in E), 2))
    others = [e for e in E if e["winner"] != "HB"]
    put("EmuHBRejected", str(sum(e["dHB"] > 2 for e in E)))
    put("EmuHBMin", fmt_down(min(e["dHB"] for e in others), 0))
    put("EmuHBMax", fmt_down(max(e["dHB"] for e in others), 0))
    put("EmuHBCopiesClose", str(sum(round(100 * e["copies"]["frac_HB_close"]) for e in others)))
    put("EmuHBDropFar", str(sum(e["drop_last"]["dHB"] > 2 for e in E)))
    put("EmuCTSClose", str(sum(e["dCTS"] < 2 for e in E)))
    far = [e["dCTS"] for e in E if e["dCTS"] >= 2]
    put("EmuCTSMin", fmt_down(min(far), 0))
    put("EmuCTSMax", fmt_down(max(far), 0))
    put("EmuCTSDropClose", str(sum(e["drop_last"]["dCTS"] < 2 for e in E)))
    eb = [(e["CTS_fit"]["eta_bg"], e["table_I"]["TC"][2]) for e in E]
    put("EmuEtaBgDiff", fmt_up(max(abs(a - b) for a, b in eb[:3] + eb[4:]), 2))
    put("EmuEtaBgEightyTwenty", f"{E[3]['CTS_fit']['eta_bg']:.2f}")
    gbn = [e["GB_fit"]["n"] for e in E if e["GB_fit"]["mu_p"] > 1e-6]
    put("EmuGBnMin", fmt_down(min(gbn), 2))
    put("EmuGBnMax", fmt_up(max(gbn), 2))
    put("EmuGBnCurves", str(len(gbn)))
    hcm = [e["HC_fit"]["m"] for e in E]
    put("EmuHCmMin", fmt_down(min(hcm), 2))
    put("EmuHCmMax", fmt_up(max(hcm), 2))
    put("EmuHCMost", str(sum(max(e["copies"]["winners"], key=e["copies"]["winners"].get) == "HC" for e in E)))
    put("EmuDropChange", str(sum(e["winner"] != e["drop_last"]["winner"] for e in E)))
    put("EmuFlagCurves", str(sum(e["flag"] for e in E)))
    t0 = em["85_30"]
    assert t0["winner"] == "T0"
    put("EmuTzeroN", f"{[t for t in t0['table'] if t['model'] == 'T0'][0]['n']:.3f}")
    put("EmuTzeroCopies", f"{100 * t0['copies']['frac_no_yield']:.0f}")
    put("EmuTzeroCloseMax", f"{t0['close_tau0_max']:.1f}")
    ratios = [e["close_tau0_max"] / e["close_tau0_min"] for e in E if e["close_tau0_min"] > 0 and len(e["close"]) > 1]
    # HB against CTS (same number of parameters) with the 5 % error scale assumed in the source
    sq = lambda e, mod: e["N"] * ([t for t in e["table"] if t["model"] == mod][0]["rms_pct"] / 100) ** 2
    put("EmuFixedScaleMax", fmt_up(max(abs(sq(e, "HB") - sq(e, "CTS")) / 0.05 ** 2 for e in E), 1))
    hbr = [[t for t in e["table"] if t["model"] == "HB"][0]["rms_pct"] for e in E]
    put("EmuHBRmsMin", fmt_down(min(hbr), 1))
    put("EmuHBRmsMax", fmt_up(max(hbr), 1))
    put("EmuSpreadPct", fmt_up(100 * (max(ratios) - 1), 0))
    put("EmuHBTauMin", f"{min(e['HB_fit']['tau0'] for e in E):.1f}")
    put("EmuHBTauMax", f"{max(e['HB_fit']['tau0'] for e in E):.1f}")
    f5 = [t for t in em["75_30"]["table"] if t["model"] == "5P"][0]
    put("EmuFiveBoundN", f"{f5['n']:.0f}")
    assert "n at bound" in f5["flags"] and em["75_30"]["winner"] == "5P"
    inner = [t for t in em["75_30"]["table"] if not t["excluded"] and "at bound" not in t["flags"]]
    nxt = min(inner, key=lambda t: t["dAICc"])
    put("EmuBoundNextModel", nxt["model"])
    put("EmuBoundNextD", fmt_down(nxt["dAICc"], 0))
    put("EmuBoundNextTau", f"{nxt['tau0']:.1f}")
    put("EmuBoundFits", str(sum("at bound" in t["flags"] and (t["model"] == e["winner"] or t["model"] in e["close"])
                                for e in E for t in e["table"])))
    lab = {"5P": "5P", "GB": "GB", "GC": "GC", "HB": "HB", "HC": "HC", "T0": "T0", "CTS": "CTS", "MB": "MB"}
    lines = []
    for k, e in zip(keys, E):
        bound = {t["model"] for t in e["table"] if "at bound" in t["flags"]}
        dag = lambda m: lab[m] + ("$^\\dagger$" if m in bound else "")
        sel = f"{dag(e['winner'])} ({e['winner_tau0']:.1f})"
        close = ", ".join(dag(m) for m in e["close"])
        rng = (f"{e['close_tau0_min']:.1f}" if len(e["close"]) == 1
               else f"{e['close_tau0_min']:.1f}--{e['close_tau0_max']:.1f}")
        nGB = f"{e['GB_fit']['n']:.2f}" if e["GB_fit"]["mu_p"] > 1e-6 else r"($\mu_p = 0$)"
        lines.append(f"{e['oil']} & {e['T']} & {e['eta_sol']:.2f} & {sel} & {close} & {rng} & "
                     f"{e['dHB']:.1f} & {e['dCTS']:.1f} & {nGB} & {e['CTS_fit']['eta_bg']:.2f} \\\\")
    with open(OUT / "table_emulsion.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
