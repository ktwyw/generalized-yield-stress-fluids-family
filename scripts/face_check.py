#!/usr/bin/env python3
"""The one data set of the boundary benchmark where the start-free 5P fit was beaten
(paper Appendix C): is the lower minimum the Heinz-Casson fit, on the face K = 0?

Regenerates that data set from its seed, fits the HC member without starting values
and compares its objective with the objectives stored in results/boundary_benchmark.csv.
Writes results/face_check.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fivep_fit as fp  # noqa: E402
from boundary_benchmark import CASES  # noqa: E402

rows = [r for r in csv.DictReader(open(ROOT / "results" / "boundary_benchmark.csv")) if float(r["noise"]) > 0]
miss = [r for r in rows if float(r["S_sf"]) > float(r["S_ms"]) * (1 + 1e-6)]
assert len(miss) == 1
m = miss[0]
gd = np.geomspace(0.01, 1000.0, 41)
rng = np.random.default_rng(100 + int(m["seed"]))
tau = fp.tau5p(gd, *CASES[m["case"]]) * (1.0 + float(m["noise"]) * rng.standard_normal(gd.size))
hc = next(f for f in fp.fit_family(gd, tau, keep_edge=True) if f["model"] == "HC")
S_hc = float(np.sum((fp.tau5p(gd, hc["tau0"], hc["mu_p"], 0.0, hc["m"], hc["m"]) / tau - 1.0) ** 2))
out = dict(case=m["case"], seed=m["seed"], S_sf=float(m["S_sf"]), S_ms=float(m["S_ms"]), S_de=float(m["S_de"]),
           S_hc=S_hc, tau0_hc=hc["tau0"], tau0_ms=float(m["tau0_ms"]), tau0_sf=float(m["tau0_sf"]))
with open(ROOT / "results" / "face_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out))
    w.writeheader()
    w.writerow(out)
print(f"{m['case']} seed {m['seed']}: S start-free 5P {out['S_sf']:.6e}, best random start {out['S_ms']:.6e}, "
      f"HC member {S_hc:.6e} (HC / best random start - 1 = {S_hc / out['S_ms'] - 1:+.2e}); "
      f"tau0: 5P {out['tau0_sf']:.4f}, random start {out['tau0_ms']:.4f}, HC {hc['tau0']:.4f}")
