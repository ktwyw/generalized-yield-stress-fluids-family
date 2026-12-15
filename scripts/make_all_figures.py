#!/usr/bin/env python3
"""Redraw every figure of the paper from the archived data in results/.

Each figure script runs in its own process; the first error stops the run.
Fig. 1 (the model family) is drawn in LaTeX (TikZ): figures/fig1_family.tex, built with pdflatex.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["fig_family_curves.py", "fig_method.py", "fig_multistart.py",
           "fig_window.py", "fig_degenerate.py", "fig_foam.py", "fig_emulsion.py"]

for s in SCRIPTS:
    print(f"--- {s}")
    subprocess.run([sys.executable, str(HERE / s)], check=True, cwd=HERE)
