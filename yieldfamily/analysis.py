"""Analysis of a measured flow curve with the five-parameter (5P) model family.

    tau^m = tau0^m + (mu_p * gdot)^m + K * gdot^n

`analyze` fits every member without starting values (yieldfamily.core), ranks
them by AICc with and without the edge rule, and raises the ambiguity flag
when the window of shear rates cannot decide whether the material has a yield
stress.  `pipe_flow` turns any fitted member into the steady laminar pipe-flow
curve (Rabinowitsch-Mooney), so that the practical consequence of a choice of
model can be read off directly.
"""

import csv
import math

import numpy as np

from . import core

_trapz = getattr(np, "trapezoid", None) or np.trapz


def predict(fit, gd):
    """Shear stress of a fitted member at the shear rates gd.

    Uses the linear coefficients of the fit: tau = (A + B gdot^m + C gdot^n)^(1/m).
    """
    gd = np.asarray(gd, dtype=float)
    m, n = fit["m"], fit["n"]
    y = fit["A"] + fit["B"] * gd ** m
    if math.isfinite(n) and fit["C"] > 0:
        y = y + fit["C"] * gd ** n
    with np.errstate(all="ignore"):
        return y ** (1.0 / m)


def on_edge(fit):
    """True when the free exponent sits on a degenerate edge (n -> 0 or n ~ m)."""
    return core.on_edge(fit)


def analyze(gd, tau):
    """Fit all members and rank them with and without the edge rule.

    Returns a dict with
      fits        every member's fit, sorted by AICc (edge fits included), each
                  with dAICc and Akaike weight relative to the screened ranking
      ranked      the members that pass the edge rule, best first
      winner      best member under the edge rule (the reported model)
      unscreened  best member when edge fits are ranked too
      close       ranked members within dAICc < 2 of the winner
      flag        True when the unscreened winner is a no-yield fit on the
                  edge n -> 0 and the screened winner has a positive yield
                  stress: the window does not resolve the yield stress
      message     one line that states the outcome in words
    """
    gd = np.asarray(gd, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if gd.size != tau.size or gd.size < 8:
        raise ValueError("need at least 8 pairs of shear rate and stress")
    if not (np.all(np.isfinite(gd)) and np.all(np.isfinite(tau))) or np.any(gd <= 0) or np.any(tau <= 0):
        raise ValueError("shear rates and stresses must be finite and positive")
    if np.unique(gd).size < 6:
        raise ValueError("need at least 6 distinct shear rates")
    o = np.argsort(gd)
    gd, tau = gd[o], tau[o]
    fits = core.fit_family(gd, tau, keep_edge=True)
    ranked = [f for f in fits if not on_edge(f)] or list(fits)
    a_min = min(f["AICc"] for f in ranked)
    w_sum = sum(math.exp(-0.5 * (f["AICc"] - a_min)) for f in ranked)
    kept = {id(f) for f in ranked}
    for f in fits:
        f["excluded"] = id(f) not in kept
        f["dAICc"] = f["AICc"] - a_min
        f["weight"] = (math.exp(-0.5 * f["dAICc"]) / w_sum if not f["excluded"]
                       else float("nan"))
    fits = sorted(fits, key=lambda f: f["AICc"])
    ranked = sorted(ranked, key=lambda f: f["AICc"])
    winner, unscreened = ranked[0], fits[0]
    flag = ("n->0" in unscreened["flags"] and unscreened["tau0"] == 0.0
            and winner["tau0"] > 0.0)
    if flag:
        message = (f"Yield stress unresolved by the window: the best fit overall is "
                   f"{unscreened['model']} without a yield stress (n = {unscreened['n']:.3f}, "
                   f"on the edge n -> 0); the edge rule selects {winner['model']} with "
                   f"tau0 = {winner['tau0']:.4g}.  Extend the data to lower shear rates.")
    else:
        close = [f["model"] for f in ranked if f["dAICc"] < 2]
        message = (f"{winner['model']} selected (tau0 = {winner['tau0']:.4g}); "
                   f"members within dAICc < 2: {', '.join(close)}.")
    if "at bound" in winner["flags"]:
        message += ("  Caution: an exponent of the selected fit lies on a bound of its search "
                    "range, so the fit is not an interior optimum.")
    if "non-monotone" in winner["flags"]:
        message += ("  Caution: the selected Carreau-Yasuda fit has n < 0, so its stress "
                    "eventually falls with the shear rate.")
    return dict(gd=gd, tau=tau, fits=fits, ranked=ranked, winner=winner,
                unscreened=unscreened, close=[f for f in ranked if f["dAICc"] < 2],
                flag=flag, message=message)


def pipe_flow(fit, tau_w, n_grid=200001, gd_range=(1e-14, 1e4)):
    """Apparent wall shear rate 4Q/(pi R^3) at the wall shear stresses tau_w.

    Rabinowitsch-Mooney: 4Q/(pi R^3) = (4/tau_w^3) int_0^tau_w tau^2 gdot(tau) dtau,
    integrated along the fitted flow curve; gdot = 0 below the yield stress.
    The rate grid is extended upwards until the flow curve reaches the largest
    wall stress, and the last interval is interpolated to tau_w.  For a fit whose
    stress does not reach tau_w (a non-monotone Carreau-Yasuda fit, a rate
    above 1e30 1/s or a stress above 1e100 Pa) the result is nan.
    """
    tw = np.atleast_1d(np.asarray(tau_w, dtype=float))
    if tw.size == 0:
        return np.empty(0, dtype=float)
    g_lo, g_hi = gd_range
    t_hi = float(predict(fit, np.array([g_hi]))[0])
    while g_hi < 1e30 and t_hi < tw.max():
        t_next = float(predict(fit, np.array([100.0 * g_hi]))[0])
        if not np.isfinite(t_next):
            break
        g_hi *= 100.0
        if t_next <= t_hi:                      # the curve has passed its maximum: stop extending
            break
        t_hi = t_next
    n = int(n_grid * math.log(g_hi / g_lo) / math.log(gd_range[1] / gd_range[0]))
    g = np.geomspace(g_lo, g_hi, n)
    t = predict(fit, g)
    with np.errstate(invalid="ignore"):
        stop = (np.diff(t) < 0) | ~np.isfinite(t[1:]) | (t[1:] > 1e100)
    if np.any(stop):                            # keep the rising part of the curve, below 1e100 Pa
        k = int(np.argmax(stop)) + 1
        g, t = g[:k], t[:k]
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (t[1:] ** 2 * g[1:] + t[:-1] ** 2 * g[:-1])
                                           * np.diff(t))))
    out = []
    for w in tw:
        if not t[0] <= w:
            out.append(0.0)
        elif w > t[-1]:
            out.append(float("nan"))
        else:
            i = int(np.searchsorted(t, w, side="right")) - 1
            I = cum[i]
            if i + 1 < t.size and t[i + 1] > t[i]:
                gw = g[i] + (g[i + 1] - g[i]) * (w - t[i]) / (t[i + 1] - t[i])
                I += 0.5 * (t[i] ** 2 * g[i] + w ** 2 * gw) * (w - t[i])
            out.append(4.0 * I / w ** 3)
    return np.array(out)


def load_csv(path):
    """Read shear rate and stress from a CSV file (UTF-8).

    Blank lines and lines that start with "#" are skipped.  Without a header
    the first two columns are used.  With a header, the columns whose names
    contain "rate" and "stress" (or "tau") are used, else the first two.
    """
    gd, tau = [], []
    ix, iy = 0, 1
    with open(path, newline="", encoding="utf-8-sig") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return np.array([]), np.array([])
    first = lines[0]
    delim = "," if "," in first else (";" if ";" in first else ("\t" if "\t" in first else None))
    rows = ([r for r in csv.reader(lines, delimiter=delim) if r and any(c.strip() for c in r)]
            if delim else [ln.split() for ln in lines])
    if rows:
        try:
            float(rows[0][0])
            float(rows[0][1])
        except (ValueError, IndexError):
            head = [h.strip().lower() for h in rows[0]]
            rx = ([i for i, h in enumerate(head) if ("shear" in h and "rate" in h) or "gdot" in h or "gamma" in h]
                  or [i for i, h in enumerate(head) if "rate" in h and "stress" not in h])
            ry = ([i for i, h in enumerate(head) if "stress" in h]
                  or [i for i, h in enumerate(head) if "tau" in h and "rate" not in h])
            if rx and ry and rx[0] != ry[0]:
                ix, iy = rx[0], ry[0]
            rows = rows[1:]
    for row in rows:
        try:
            x, y = float(row[ix]), float(row[iy])
        except (ValueError, IndexError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        gd.append(x)
        tau.append(y)
    return np.array(gd), np.array(tau)


def table(result):
    """The ranking as printable text."""
    lines = [f"{'model':<5}{'k':>2} {'dAICc':>8} {'weight':>7} {'rms %':>7} "
             f"{'tau0':>10} {'mu_p':>10} {'K':>10} {'m':>7} {'n':>7}  flags"]
    for f in result["fits"]:
        w = "excl." if f["excluded"] else f"{f['weight']:.3f}"
        lines.append(f"{f['model']:<5}{f['k']:>2} {f['dAICc']:>8.2f} {w:>7} "
                     f"{100 * f['rms']:>7.3f} {f['tau0']:>10.4g} {f['mu_p']:>10.4g} "
                     f"{f['K']:>10.4g} {f['m']:>7.3f} {f['n']:>7.3f}  {f['flags']}")
    return "\n".join(lines)
