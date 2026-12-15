#!/usr/bin/env python3
"""A curve without a yield stress that fits the foam as well as the HB fit (paper Sec. 3.7).

The fitted Herschel-Bulkley stress is multiplied by 1 - exp(-rate / rate_star), with
rate_star one fifth of the lowest measured rate.  The curve has a finite viscosity
tau0 / rate_star at low rates and no yield stress; it is not refitted and it is not a
member of the family.  Writes results/foam_regularized_check.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yieldfamily as yf  # noqa: E402

gd, tau = yf.load_csv(ROOT / "data" / "external" / "foam_sles_fig3b_digitized.csv")
fo = json.loads((ROOT / "results" / "foam_example.json").read_text())
hb = next(t for t in fo["table"] if t["model"] == "HB")
f = hb["tau0"] + hb["K"] * gd ** hb["n"]
rate_star = gd.min() / 5.0
g = f * (1.0 - np.exp(-gd / rate_star))
rms = lambda y: 100 * float(np.sqrt(np.mean((y / tau - 1.0) ** 2)))
out = dict(N=gd.size, rate_star=rate_star, rms_hb_pct=rms(f), rms_reg_pct=rms(g),
           max_diff_pct=100 * float(np.max(1.0 - g / f)), eta0=hb["tau0"] / rate_star)
with open(ROOT / "results" / "foam_regularized_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out))
    w.writeheader()
    w.writerow(out)
print(out)
