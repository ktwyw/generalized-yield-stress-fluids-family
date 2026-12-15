#!/usr/bin/env python3
"""Digitize Fig. 1 of Caggioni, Trappe & Spicer, J. Rheol. 64 (2020) 413-422.

Reads the raster of Fig. 1 that is embedded in the article PDF (page 4,
1000 x 1110 pixels at 300 dpi; not redistributed here), for example

    pdfimages -png -f 4 -l 4 article.pdf fig1    # -> fig1-000.png
    python scripts/digitize_emulsions.py fig1-000.png

and writes data/external/caggioni2020_fig1_digitized.csv (filled symbols,
shear rates 1-100 1/s, the range the source fitted).

Method.  Pixels that are dark or red belong to markers or fitted lines; a
binary opening with a disk of radius 3 pixels removes the thin lines.  The
rates follow the logarithmic grid 10^(k/10).  In each column of the grid the
three markers of a panel (circle, square, triangle up in panel a; hexagon,
star, diamond in panel b) are rendered at their measured size, opened in the
same way, and their vertical positions (and a common horizontal shift) are
fitted to the opened image by coordinate search in quarter-pixel steps, which
also separates overlapping markers.  Pixel rows are converted to stresses with
the major ticks at 10 and 100 Pa.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.draw import polygon as skpoly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "caggioni2020_fig1_digitized.csv"
X0, X1 = 112, 975                                   # frame columns at 0.1 and 1000 1/s
PANELS = {"a": dict(y100=162.0, y10=391.0, kinds=("o", "s", "^"), oil=75),
          "b": dict(y100=712.0, y10=941.5, kinds=("h", "*", "D"), oil=85)}
TEMPS = (20, 30, 40)                                # top to bottom in each panel
ETA_SOL = {20: 0.69, 30: 0.12, 40: 0.03}            # Table I of the source, Pa s
HEIGHT = {"o": 17, "s": 17, "^": 17, "h": 17, "*": 11.6, "D": 22}   # column extent, px
S = 4                                               # supersampling for rendering


def shape(kind):
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    if kind == "o":
        return np.c_[8.5 * np.cos(t), 8.5 * np.sin(t)]
    if kind == "s":
        return np.array([[-8.5, -8.5], [8.5, -8.5], [8.5, 8.5], [-8.5, 8.5]])
    if kind == "^":
        return np.array([[0, -8.5], [-8.5, 8.5], [8.5, 8.5]])
    if kind == "h":
        a = np.deg2rad(90 + 60 * np.arange(6))
        return np.c_[8.5 * np.cos(a), -8.5 * np.sin(a)]
    if kind == "*":
        a = np.deg2rad(90 + 36 * np.arange(10))
        r = np.where(np.arange(10) % 2 == 0, 8.41, 8.41 * 0.381966)
        return np.c_[r * np.cos(a), -r * np.sin(a)]
    if kind == "D":
        return np.array([[0, -11.0], [11.0, 0], [0, 11.0], [-11.0, 0]])
    raise ValueError(kind)


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= r * r


def render(kinds, centres, x0, y0, w, h):
    img = np.zeros((h * S, w * S), bool)
    for k, (cx, cy) in zip(kinds, centres):
        p = shape(k)
        rr, cc = skpoly((p[:, 1] + cy - y0 + 0.5) * S - 0.5, (p[:, 0] + cx - x0 + 0.5) * S - 0.5,
                        shape=img.shape)
        img[rr, cc] = True
    return ndi.binary_opening(img, structure=disk(3 * S))


def runs_in_column(mask, x, top, bot):
    col = mask[top:bot, x - 1:x + 2].sum(1) >= 2
    out, start = [], None
    for y, v in enumerate(col):
        if v and start is None:
            start = y
        if not v and start is not None:
            out.append((start + top, y - 1 + top))
            start = None
    return [(a, b) for a, b in out if b - a + 1 >= 7]


def initial(runs, kinds):
    if len(runs) == 3:
        y = [(a + b) / 2 for a, b in runs]
        if kinds[1] == "*":
            y[1] = runs[1][0] + 8.41
        return y
    if len(runs) == 2:
        (a1, b1), (a2, b2) = runs
        if b1 - a1 + 1 > HEIGHT[kinds[0]] + 4:      # first and second marker merged
            return [a1 + HEIGHT[kinds[0]] / 2, b1 - HEIGHT[kinds[1]] / 2, (a2 + b2) / 2]
        top2 = a2 + (8.41 if kinds[1] == "*" else HEIGHT[kinds[1]] / 2)
        return [(a1 + b1) / 2, top2, b2 - HEIGHT[kinds[2]] / 2]
    a, b = runs[0]
    return [a + HEIGHT[kinds[0]] / 2, (a + b) / 2, b - HEIGHT[kinds[2]] / 2]


def fit_column(opened, xc, kinds, init):
    x0, w = int(xc) - 16, 33
    y0 = int(min(init)) - 16
    h = int(max(init) - min(init)) + 33
    obs = np.kron(opened[y0:y0 + h, x0:x0 + w], np.ones((S, S), bool))

    def score(c, dx):
        m = render(kinds, [(xc + dx, c[0]), (xc + dx, c[1]), (xc + dx, c[2])], x0, y0, w, h)
        return (m == obs).mean()

    cur, dx = np.array(init, float), 0.0
    best = score(cur, dx)
    for step in (2.0, 1.0, 0.5, 0.25):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for sgn in (-1, 1):
                    c, d = cur.copy(), dx
                    if i < 3:
                        c[i] += sgn * step
                    else:
                        d += sgn * step
                    if not c[0] < c[1] < c[2]:
                        continue
                    s = score(c, d)
                    if s > best + 1e-9:
                        best, cur, dx = s, c, d
                        improved = True
    return cur


def main(path):
    im = np.array(Image.open(path).convert("RGB")).astype(float)
    if im.shape[:2] != (1110, 1000):
        sys.exit(f"expected the 1000 x 1110 raster of Fig. 1, got {im.shape[1]} x {im.shape[0]}")
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    red = (r > g + 60) & (r > b + 60)
    mask = (im.sum(2) < 382) | red
    opened = ndi.binary_opening(mask, structure=disk(3))
    bounds = {"a": (5, 457), "b": (556, 1008)}
    rows = []
    for p, cfg in PANELS.items():
        top, bot = bounds[p]
        for k in range(0, 21):
            rate = 10 ** (k / 10)
            xc = X0 + (np.log10(rate) + 1) / 4 * (X1 - X0)
            runs = runs_in_column(mask, int(round(xc)), top, bot)
            y = fit_column(opened, xc, cfg["kinds"], initial(runs, cfg["kinds"]))
            for T, yy in zip(TEMPS, y):
                stress = 10 ** (1 + (cfg["y10"] - yy) / (cfg["y10"] - cfg["y100"]))
                rows.append((cfg["oil"], T, ETA_SOL[T], f"{rate:.6g}", f"{stress:.4g}"))
    rows.sort(key=lambda t: (t[0], t[1], float(t[3])))
    with open(OUT, "w", newline="") as f:
        f.write("# Digitized from Fig. 1 of M. Caggioni, V. Trappe, P. T. Spicer, J. Rheol. 64, 413-422 (2020), "
                "doi:10.1122/1.5120633.\n")
        f.write("# Plot-derived values, not the original measurements: filled symbols only "
                "(shear rates 1-100 1/s, the range fitted in the source).\n")
        f.write("# Shear rates are the logarithmic grid of the measurement (10 per decade); stresses read from "
                "marker centres (about +/-0.5% reading accuracy).\n")
        f.write("# eta_sol_Pa_s: viscosity of the continuous phase (11 wt.% LAS solution) from Table I of the source.\n")
        w = csv.writer(f)
        w.writerow(["oil_wt_pct", "T_C", "eta_sol_Pa_s", "shear_rate_s_inv", "stress_Pa"])
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} points)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
