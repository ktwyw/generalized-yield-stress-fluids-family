#!/usr/bin/env python3
"""Reference fits for the browser app's test (tests/test_app.js).

Fits six flow curves with the Python package and stores, for every member,
S, AICc, the parameters and the notes, together with the selected member,
the best member overall and the ambiguity flag: the measured foam, the 5P test
fluid, the no-yield control, and Herschel-Bulkley, Carreau-Yasuda (eta_inf = 0)
and generalized Bingham fluids.  Writes tests/app_reference.json; then

    node tests/test_app.js

checks that the app's JavaScript gives the same fits.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yieldfamily as yf  # noqa: E402
from yieldfamily import core  # noqa: E402


def noisy(fun, lo, hi, npts, s, seed):
    g = np.geomspace(lo, hi, npts)
    r = np.random.default_rng(seed)
    return g, fun(g) * (1 + s * r.standard_normal(g.size))


def main():
    cases = {"foam": yf.load_csv(ROOT / "data" / "external" / "foam_sles_fig3b_digitized.csv"),
             "5P": noisy(lambda g: core.tau5p(g, 5, 0.1, 1, 0.5, 0.2), 50 * 10 ** -2.5, 50 * 10 ** 2.5, 41, 0.02, 1),
             "control": noisy(lambda g: core.tau5p(g, 0, 0.1, 1, 0.5, 0.03), 0.01, 1000, 41, 0.03, 1),
             "HB": noisy(lambda g: core.tau5p(g, 5, 0, 2, 1, 0.4), 0.01, 100, 33, 0.01, 2),
             "CY": noisy(lambda g: core.tau_cy0(g, 100, 1, 2, 0.3), 0.01, 100, 33, 0.01, 3),
             "GB": noisy(lambda g: core.tau5p(g, 5, 0.05, 4, 1, 0.35), 0.05, 5000, 41, 0.01, 4)}
    out = {}
    for k, (g, t) in cases.items():
        o = np.argsort(g)
        g, t = g[o], t[o]
        r = yf.analyze(g, t)
        out[k] = dict(gd=g.tolist(), tau=t.tolist(), winner=r["winner"]["model"],
                      unscreened=r["unscreened"]["model"], flag=bool(r["flag"]),
                      fits={f["model"]: {q: (f[q] if q == "flags" else float(f[q]))
                                         for q in ("S", "AICc", "tau0", "mu_p", "K", "m", "n", "flags", "dAICc")}
                            for f in r["fits"]})
        print(k, r["winner"]["model"], "flag" if r["flag"] else "")
    (ROOT / "tests" / "app_reference.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
