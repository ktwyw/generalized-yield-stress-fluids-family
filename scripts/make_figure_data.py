#!/usr/bin/env python3
"""Compute and archive the data behind the method and example figures.

Writes, under results/:
  family_curves.npz     flow curves of the members of the family, and the shares
                        of the three terms and the local slope for the 5P test
                        fluid and the fluid with separated crossovers (Fig. 2)
  method_n_scan.npz     S(n) and F(n) at fixed m, and the profile S(m) (Fig. 3)
  method_landscape.npz  exact objective over the (m, n) plane and the root
                        branches n*(m) of the determinant (Fig. 3c)
  degenerate_example.npz  one data set where a weak power law imitates the
                        yield stress: data, 5P fit and tau0 = 0 fit (Fig. 5a)
  exact_recovery.csv    every member fitted to its own noise-free data (Table 2)

All random draws are seeded; run from any folder:
    python3 scripts/make_figure_data.py
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fivep_fit as fp  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
SPEC = {(s["key"], bool(s.get("n_from_m"))): s for s in fp.MODELS}


# ---------------------------------------------------------------- Fig. 2
def family_curves():
    gd = np.geomspace(1e-4, 1e4, 400)
    curves = {
        "5P": fp.tau5p(gd, 5.0, 0.10, 1.0, 0.5, 0.20),
        "GB": fp.tau5p(gd, 5.0, 0.05, 4.0, 1.0, 0.35),
        "GC": fp.tau5p(gd, 5.0, 0.0, 1.0, 0.5, 0.20),   # the 5P example with mu_p = 0
        "HB": fp.tau5p(gd, 5.0, 0.0, 4.0, 1.0, 0.35),
        "HC": fp.tau5p(gd, 5.0, 0.10, 0.0, 0.5, 0.5),
        "T0": fp.tau5p(gd, 0.0, 0.10, 1.0, 0.5, 0.20),
        "CY": fp.tau_cy0(gd, 100.0, 1.0, 2.0, 0.3),
    }
    # self-checks: yield stress members tend to 5 Pa, the CY member to eta0*gd
    tiny = np.array([1e-30])
    for args in ((5.0, 0.10, 1.0, 0.5, 0.20), (5.0, 0.05, 4.0, 1.0, 0.35),
                 (5.0, 0.0, 1.0, 0.5, 0.20), (5.0, 0.0, 4.0, 1.0, 0.35)):
        assert abs(fp.tau5p(tiny, *args)[0] / 5.0 - 1.0) < 1e-3, args
    assert abs(curves["CY"][0] / (100.0 * gd[0]) - 1.0) < 1e-6
    # Terms of tau^m for the 5P test fluid and the fluid with separated crossovers
    # (mu_p = 0.01): their shares w_j and the local slope d ln tau / d ln gdot
    # = (1/m) sum_j w_j p_j with p = (0, m, n); its derivative is Var_w(p)/m >= 0.
    terms = {}
    for tag, mup in (("base", 0.10), ("sep", 0.01)):
        tau0, K, m, n = 5.0, 1.0, 0.5, 0.20
        a, b, c = tau0 ** m + 0 * gd, (mup * gd) ** m, K * gd ** n
        tot = a + b + c
        w = np.vstack([a, b, c]) / tot
        slope = (w[1] * m + w[2] * n) / m
        terms[f"w_{tag}"] = w
        terms[f"slope_{tag}"] = slope
        terms[f"cross_{tag}"] = np.array([(tau0 ** m / K) ** (1 / n),           # yield = power law
                                          tau0 / mup,                            # yield = plastic
                                          (K / mup ** m) ** (1 / (m - n))])      # plastic = power law
        assert np.all(np.diff(slope) >= -1e-12)     # the slope never decreases
    np.savez(RES / "family_curves.npz", gd=gd, **curves, **terms)
    print("family_curves.npz; crossovers base", np.round(terms["cross_base"], 1),
          "sep", np.round(terms["cross_sep"], 1))


# ---------------------------------------------------------------- Fig. 3
def weighted_S(X, y, w, m, n, terms):
    """Minimum over the coefficients of the weighted sum of squares at fixed (m, n)."""
    Phi = fp._design(X, m, n, terms)
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(Phi * sw[:, None], y * sw, rcond=None)
    r = Phi @ c - y
    return float(np.sum(w * r * r))


def method_scan():
    truth = (5.0, 0.10, 1.0, 0.5, 0.20)                 # tau0, mu_p, K, m, n
    gd = np.geomspace(50 * 10**-3.5, 50 * 10**3.5, 57)  # 7 decades, 8 per decade
    tau_exact = fp.tau5p(gd, *truth)
    rng = np.random.default_rng(1)
    tau_noisy = tau_exact * (1.0 + 0.01 * rng.standard_normal(gd.size))
    spec = SPEC[("5P", False)]
    x0 = math.sqrt(gd.min() * gd.max())
    X = gd / x0
    m = truth[3]
    ns = np.linspace(0.02, 1.2, 1181)
    out = dict(gd=gd, tau_exact=tau_exact, tau_noisy=tau_noisy, m_fixed=m, n=ns)
    for tag, tau in (("exact", tau_exact), ("noisy", tau_noisy)):
        y = tau**m
        w = 1.0 / (m * y) ** 2
        F = fp._det_grid(X, y, w, m, ns, spec["terms"])
        S = np.array([weighted_S(X, y, w, m, n, spec["terms"]) for n in ns])
        roots = fp._n_roots(X, y, w, m, spec)
        out[f"F_{tag}"] = F
        out[f"S_{tag}"] = S
        out[f"roots_{tag}"] = np.array(roots)
        r = fp.fit_5p(gd, tau)
        out[f"prof_m_{tag}"] = r["profile_m"]
        out[f"prof_S_{tag}"] = r["profile_S"]
        out[f"fit_{tag}"] = np.array([r[k] for k in fp.NAMES] + [r["S"]])
    # the genuine root of the exact data is the true n
    assert np.min(np.abs(out["roots_exact"] - truth[4])) < 1e-8
    np.savez(RES / "method_n_scan.npz", **out)
    print("method_n_scan.npz, roots exact:", np.round(out["roots_exact"], 6),
          "noisy:", np.round(out["roots_noisy"], 4))


def method_landscape():
    """Exact relative objective S over a grid of (m, n) for the noisy data of Fig. 3:
    at every grid point the three coefficients are fitted by bounded least squares
    (non-negative) on the exact relative residual.  Also the genuine roots n*(m)
    of the determinant on a finer m grid (the branches the method follows)."""
    from scipy.optimize import least_squares
    d = np.load(RES / "method_n_scan.npz")
    gd, tau = d["gd"], d["tau_noisy"]
    spec = SPEC[("5P", False)]
    x0 = math.sqrt(gd.min() * gd.max())
    X = gd / x0
    ms = np.linspace(0.1, 2.0, 77)
    ns = np.linspace(0.02, 1.2, 119)
    S = np.full((ns.size, ms.size), np.nan)
    for j, m in enumerate(ms):
        y = tau ** m
        w = 1.0 / (m * y) ** 2
        sw = np.sqrt(w)
        for i, n in enumerate(ns):
            sp = dict(spec, n=float(n))
            Phi = fp._design(X, m, n, spec["terms"])
            c, *_ = np.linalg.lstsq(Phi * sw[:, None], y * sw, rcond=None)
            c0 = np.maximum(c, 1e-12 * max(1.0, np.max(np.abs(c))))
            sol = least_squares(fp._resid, c0, args=(sp, X, tau, m), bounds=(0.0, np.inf),
                                method="trf", x_scale="jac", max_nfev=200)
            S[i, j] = np.sum(sol.fun ** 2)
    mr = np.linspace(0.1, 2.0, 191)
    branch_m, branch_n = [], []
    for m in mr:
        y = tau ** m
        w = 1.0 / (m * y) ** 2
        for r in fp._n_roots(X, y, w, m, spec):
            branch_m.append(m)
            branch_n.append(r)
    fit = d["fit_noisy"]
    assert S.min() >= fit[5] * (1 - 1e-6)            # the polished fit is the lowest point
    np.savez(RES / "method_landscape.npz", m=ms, n=ns, S=S, branch_m=np.array(branch_m),
             branch_n=np.array(branch_n), fit=fit)
    print(f"method_landscape.npz: S_min on grid / S_fit = {S.min() / fit[5]:.4f}")


# ---------------------------------------------------------------- Fig. 7
def degenerate_example():
    """5P truth: the first data set (5-6 decades, 0.5-2% noise, seeds 0-19)
    where, with every fit ranked, AICc picks tau0 = 0 with n -> 0 while the
    5P fit itself is off the edges and finds the yield stress within 20%."""
    label, true_key, _, fun, centre = fp.TRUTH_LIB["5P"]
    found = None
    for D in (5.0, 6.0):
        for s in (0.005, 0.01, 0.02):
            npts = int(round(8 * D)) + 1
            gd = np.geomspace(centre * 10 ** (-D / 2), centre * 10 ** (D / 2), npts)
            for seed in range(20):
                rng = np.random.default_rng([seed, int(round(10 * D)), int(round(1e4 * s))])
                tau = fun(gd) * (1.0 + s * rng.standard_normal(gd.size))
                res = fp.fit_family(gd, tau, keep_edge=True)
                t0 = res[0]
                p5 = next(r for r in res if r["model"] == "5P")
                if (t0["model"] == "T0" and "n->0" in t0["flags"] and not p5["flags"]
                        and abs(p5["tau0"] / 5.0 - 1.0) < 0.2):
                    found = (D, s, seed, gd, tau, t0, p5, res)
                    break
            if found:
                break
        if found:
            break
    if not found:
        raise RuntimeError("no suitable example found")
    D, s, seed, gd, tau, t0, p5, res = found
    ranked = [r for r in res if not fp.on_edge(r)]
    win_rule = min(ranked, key=lambda r: r["AICc"])
    gfine = np.geomspace(1e-5, 1e5, 500)
    tau_t0 = (t0["B"] * gfine ** t0["m"] + t0["C"] * gfine ** t0["n"]) ** (1 / t0["m"])
    tau_5p = fp.tau5p(gfine, p5["tau0"], p5["mu_p"], p5["K"], p5["m"], p5["n"])
    keys = ("tau0", "mu_p", "K", "m", "n", "S", "AICc")
    # per-rate predictions on the sampled window, archived with the data
    pred_5p = fp.tau5p(gd, p5["tau0"], p5["mu_p"], p5["K"], p5["m"], p5["n"])
    pred_t0 = (t0["B"] * gd ** t0["m"] + t0["C"] * gd ** t0["n"]) ** (1 / t0["m"])
    r5, rt = 100 * (pred_5p / tau - 1), 100 * (pred_t0 / tau - 1)
    with open(RES / "degenerate_example.csv", "w") as fh:
        fh.write("shear_rate,tau_obs,tau_true,tau_fit_5P,tau_fit_T0,resid_5P_pct,resid_T0_pct\n")
        for row in zip(gd, tau, fun(gd), pred_5p, pred_t0, r5, rt):
            fh.write(",".join(f"{v:.10g}" for v in row) + "\n")
    np.savez(RES / "degenerate_example.npz", gd=gd, tau=tau, seed=seed, decades=D,
             noise=s, gfine=gfine, tau_true=fun(gfine), tau_t0=tau_t0, tau_5p=tau_5p,
             t0=np.array([t0[k] for k in keys]), p5=np.array([p5[k] for k in keys]),
             winner_rule=win_rule["model"], rms5=np.sqrt(np.mean(r5 ** 2)),
             rmst0=np.sqrt(np.mean(rt ** 2)), maxdiff=np.max(abs(r5 - rt)),
             rmsdiff=np.sqrt(np.mean((r5 - rt) ** 2)))
    print(f"degenerate_example.npz: {D:g} decades, {s:.1%} noise, seed {seed}; "
          f"tau0=0 fit n={t0['n']:.3f}; 5P tau0={p5['tau0']:.3f}, "
          f"AICc(5P)-AICc(tau0=0)={p5['AICc'] - t0['AICc']:.2f}; "
          f"winner under the edge rule: {win_rule['model']}")


# ---------------------------------------------------------------- Table 2
def exact_recovery():
    gd = np.geomspace(0.01, 1000.0, 41)
    cases = [  # key, CY branch, (tau0, mu_p, K, m, n) or CY parameters
        ("5P", False, (5.0, 0.10, 1.0, 0.5, 0.20)),
        ("5P", False, (5.0, 0.50, 0.2, 0.5, 0.90)),
        ("GC", False, (5.0, 0.0, 1.5, 0.6, 0.30)),
        ("GB", False, (5.0, 0.05, 4.0, 1.0, 0.35)),
        ("T0", False, (0.0, 0.10, 2.0, 0.6, 0.25)),
        ("HC", False, (5.0, 0.10, 0.0, 0.5, 0.50)),
        ("HB", False, (5.0, 0.0, 2.0, 1.0, 0.40)),
        ("MB", False, (5.0, 0.05, 1e-4, 1.0, 2.0)),
        ("CTS", False, (5.0, 0.05, 0.8, 1.0, 0.5)),
    ]
    rows = []
    for key, cy, p in cases:
        tau = fp.tau5p(gd, *p)
        r = fp.fit_model(gd, tau, SPEC[(key, cy)])
        errs = [abs(r[k] / v - 1.0) if v != 0 else abs(r[k]) for k, v in zip(fp.NAMES, p)]
        rows.append(dict(model=key, label=SPEC[(key, cy)]["label"], k=SPEC[(key, cy)]["k"],
                         tau0=p[0], mu_p=p[1], K=p[2], m=p[3], n=p[4],
                         max_rel_err=max(errs), S=r["S"]))
    # Carreau-Yasuda (eta_inf = 0) through the m < 0 branch of the tau0 = 0 member
    eta0, lam, a, ncy = 100.0, 1.0, 2.0, 0.3
    r = fp.fit_model(gd, fp.tau_cy0(gd, eta0, lam, a, ncy), SPEC[("T0", True)])
    errs = [abs(r["eta0"] / eta0 - 1), abs(r["lam"] / lam - 1), abs(r["a"] / a - 1),
            abs(r["n_cy"] / ncy - 1)]
    rows.append(dict(model="CY", label="Carreau-Yasuda, eta_inf = 0 (T0, m < 0)", k=4,
                     tau0=0.0, mu_p=eta0, K=float("nan"), m=a / (ncy - 1), n=a / (ncy - 1) + a,
                     max_rel_err=max(errs), S=r["S"]))
    with open(RES / "exact_recovery.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = max(r["max_rel_err"] for r in rows)
    assert worst < 1e-8, worst
    print(f"exact_recovery.csv, worst relative parameter error {worst:.1e}")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    family_curves()
    method_scan()
    method_landscape()
    degenerate_example()
    exact_recovery()
