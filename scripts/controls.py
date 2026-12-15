#!/usr/bin/env python3
"""Further selection controls, in the design of Table 4 (41 rates, 0.01-1000 1/s,
3% relative Gaussian noise on the true stress, seeds 0-19).

  T0-n0.03 ... T0-n0.2  no yield stress: tau^m = (mu_p gdot)^m + K gdot^n,
                        m = 0.5, mu_p = 0.1 Pa s, K = 1, n = 0.03, 0.06, 0.1, 0.2
  T0-n0.45              no yield stress, n close to m (n = 0.45, m = 0.5)
  HC-m0.7               Heinz-Casson away from the Casson intersection:
                        tau^0.7 = 5^0.7 + (0.1 gdot)^0.7

The first two groups are the negative controls for the edge rule: a
positive-branch fluid without a yield stress whose exponent is small or close
to m.  HC-m0.7 is a generic member that, unlike the Casson curve (m = 1/2),
is not also a CTS, GB or GC curve.

Every member is fitted and stored, as in archive_fits.py
(results/archive/controls.csv), so that rankings with and without the edge
rule can both be reported.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import fivep_fit as fp  # noqa: E402
from archive_fits import rows_for, write  # noqa: E402

CONTROLS = {
    **{f"T0-n{n:g}": ("T0", 0.0, (lambda g, n=n: fp.tau5p(g, 0.0, 0.10, 1.0, 0.5, n)))
       for n in (0.03, 0.06, 0.1, 0.2, 0.45)},
    "HC-m0.7": ("HC", 5.0, lambda g: fp.tau5p(g, 5.0, 0.10, 0.0, 0.7, 0.7)),
}


def main():
    gd = np.geomspace(0.01, 1000.0, 41)
    rows = []
    for key, (true_model, tau0_t, fun) in CONTROLS.items():
        for seed in range(20):
            rng = np.random.default_rng(seed)
            tau = fun(gd) * (1.0 + 0.03 * rng.standard_normal(gd.size))
            rows += rows_for(gd, tau, dict(study="control", truth=key, true_model=true_model,
                                           decades=5.0, noise=0.03, seed=seed,
                                           tau0_true=tau0_t))
        print(key, flush=True)
    write(rows, "controls")


if __name__ == "__main__":
    main()
