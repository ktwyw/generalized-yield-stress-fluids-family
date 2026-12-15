"""Command line: fit the model family to a two-column CSV of shear rate and stress.

    yieldfamily mydata.csv                # ranking, ambiguity flag
    yieldfamily mydata.csv --pipe 30,50   # also 4Q/(pi R^3) at these wall stresses
    python -m yieldfamily mydata.csv      # the same without installing

The study commands of the paper (demo, multistart, select, window, dump) are
run with `python fivep_fit.py <command>` from the repository root.
"""

import argparse
import sys

import numpy as np

from .analysis import analyze, load_csv, pipe_flow, table


def main(argv=None):
    ap = argparse.ArgumentParser(prog="yieldfamily", description=__doc__.split("\n")[0])
    ap.add_argument("csv", help="two columns: shear rate (1/s), shear stress (Pa)")
    ap.add_argument("--pipe", default="", help="comma-separated wall shear stresses (Pa)")
    args = ap.parse_args(argv)
    gd, tau = load_csv(args.csv)
    n_uniq = len(set(gd.tolist()))
    if gd.size >= 16 and n_uniq <= gd.size // 3:
        print(f"note: only {n_uniq} distinct shear rates among {gd.size} rows; if this file holds "
              "multiple curves, split them first or open it in web/yield_stress_family_fit.html (batch mode).\n",
              file=sys.stderr)
    res = analyze(gd, tau)
    print(f"{gd.size} points, shear rates {gd.min():.3g}-{gd.max():.3g} 1/s\n")
    print(table(res))
    print("\n" + res["message"])
    if args.pipe:
        tw = np.array([float(x) for x in args.pipe.split(",")])
        print("\napparent wall shear rate 4Q/(pi R^3) (1/s)")
        print("model " + "".join(f"{w:>11.4g}" for w in tw))
        for f in res["ranked"]:
            q = pipe_flow(f, tw)
            print(f"{f['model']:<6}" + "".join(f"{v:>11.4g}" for v in q))
        if any(f["excluded"] for f in res["fits"]):
            print("(excluded edge fits are not listed)")


if __name__ == "__main__":
    main()
