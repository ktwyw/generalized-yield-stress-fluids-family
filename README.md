# Fitting a family of yield-stress models without starting values and recognizing an unresolved yield stress

Code, data, figure sources, an executed tutorial and a browser app for the paper

> Y. Wang, *Fitting a family of yield-stress models without starting values and recognizing an unresolved yield stress*, submitted to the Journal of Non-Newtonian Fluid Mechanics (2026).

The five-parameter (5P) model writes a power of the stress as the sum of a yield-stress term, a plastic-viscosity term whose rate exponent equals that power, and a power-law term:

    tau^m = tau0^m + (mu_p * gdot)^m + K * gdot^n

| key | member | k | restriction |
|-----|--------|---|-------------|
| 5P  | five-parameter model | 5 | none |
| GC  | generalized Casson (Shul'man; Ofoli et al.) | 4 | mu_p = 0 |
| GB  | generalized Bingham (Zhaidarbek et al. 2023) | 4 | m = 1 |
| T0  | no yield stress; Sisko at m = 1, Carreau–Yasuda with eta_inf = 0 for m < 0 | 4 | tau0 = 0 |
| HC  | Heinz–Casson | 3 | n = m, K = 0 |
| HB  | Herschel–Bulkley | 3 | m = 1, mu_p = 0 |
| MB  | modified Bingham | 3 | m = 1, n = 2 |
| CTS | Caggioni et al. (2020) | 3 | m = 1, n = 1/2 |

Casson (HC with m = 1/2), Bingham and Robertson–Stiff (GC with n = 1) are special cases.

Every member is fitted by one procedure that needs no starting values. At fixed m the model is linear in tau0^m, mu_p^m and K, which are eliminated by least squares; the optimal n is a root of a consistency determinant, which is proportional to the derivative of the projected sum of squares and so also identifies its spurious roots; m is found from the profile of the residual. Members are ranked by the corrected Akaike criterion (AICc). A fit whose free exponent sits on a degenerate edge (n → 0, or n ≈ m) is a smaller member in disguise and is left out of the ranking; when the best fit overall is such a no-yield edge fit while the edge rule selects a member with a yield stress, a flag reports that the window of shear rates does not resolve the yield stress. Two further notes are attached to a fit and reported with it: `m at bound` or `n at bound`, when an exponent stops at the end of its search range, and `non-monotone`, when a fit on the Carreau–Yasuda branch has a negative power-law index.

## Contents

| folder | what it holds |
|--------|---------------|
| `yieldfamily/` | the Python package: `core.py` (the start-free fit and the study commands), `analysis.py` (ranking with and without the edge rule, the flag, pipe flow), `cli.py` |
| `fivep_fit.py` | the study commands of the paper (`demo`, `multistart`, `select`, `fit`, `window`, `dump`) |
| `scripts/` | one script per figure, table and archived result; `verify_numbers.py` checks every number stated in words |
| `results/` | archived results of all synthetic studies and figure curves, `results/archive/` holds every member's fit of every synthetic data set, `results/latex/` the number macros and tables |
| `data/external/` | the measured foam flow curve and six emulsion flow curves (plot-derived; see `data/README.md`) |
| `figures/` | Figs. 1–9 of the paper (PDF and PNG), the LaTeX source of Fig. 1 (`fig1_family.tex`) and the graphical abstract |
| `notebooks/` | executed tutorial: `tutorial_yield_stress_family.ipynb` |
| `web/` | `yield_stress_family_fit.html`, a single-file browser app (no installation, no external libraries) |
| `tests/` | `pytest` tests and Node.js browser-app parity and feature tests |

## Install and use

Python 3.9 or later with NumPy 2 and SciPy; matplotlib and seaborn for the figures, Jupyter for the notebook.

    pip install -r requirements.txt     # or: pip install -e .
    python -m yieldfamily mydata.csv    # rank all members, report the flag
    python -m yieldfamily mydata.csv --pipe 30,50,100   # and 4Q/(pi R^3) at these wall stresses

`mydata.csv` holds shear rate (1/s) and shear stress (Pa); a header line is allowed (columns named `...rate...` and `...stress...` are picked out). The command line fits one flow curve per file. For a file with several curves, such as `data/external/caggioni2020_fig1_digitized.csv`, use `scripts/emulsion_example.py` or the batch mode of the browser app. From Python:

```python
import yieldfamily as yf
gd, tau = yf.load_csv("data/external/foam_sles_fig3b_digitized.csv")
res = yf.analyze(gd, tau)
print(yf.table(res))
print(res["message"])           # winner, members within dAICc < 2, or the flag
q = yf.pipe_flow(res["winner"], [35.0, 60.0, 100.0])   # 4Q/(pi R^3) in 1/s
```

In the table, `dAICc` below 2 means about as good as the best and above 10 no support; `excl.` marks an edge fit left out of the ranking. Flags: `n->0` (the power-law term is nearly constant and acts as a yield stress), `n~m` (the plastic and power-law terms coincide), `X=0` (that coefficient vanished, so the fit is a smaller member).

## Browser app

Open `web/yield_stress_family_fit.html` in any modern browser, or use the hosted copy at <https://ktwyw.github.io/generalized-yield-stress-fluids-family/web/yield_stress_family_fit.html>. Paste or upload a single flow curve or a multi-curve batch CSV, try the built-in foam, six-curve emulsion and negative-control examples, or generate synthetic data from any member (including the Carreau–Yasuda branch). The app fits all members in a background Web Worker with the same start-free procedure as the Python package, ranks them with the edge rule, reports the unresolved-yield flag, and provides interactive member overlays, click-to-mute point trimming, regime-share and crossover diagnostics with next-measurement guidance, a 95% profile-likelihood interval over m, a reading-noise perturbation check, a dimensional and dimensionless pipe-flow and plug-velocity-profile workbench, and SVG, PNG, CSV, JSON, LaTeX, Python and shareable-link exports. All computation runs locally in the browser.

## Reproducing the paper

The scripts read only the archived results in `results/`, apart from those that create them. Run from the repository root:

    python scripts/make_figure_data.py    # data for Figs. 2, 3, 5a and Table 2 (exact recovery)
    python scripts/edge_sensitivity.py    # tolerance of the edge rule
    python scripts/grid_sensitivity.py    # search-grid sensitivity and timing
    python scripts/archive_fits.py        # every member's fit in the window and selection studies (slow)
    python scripts/rescore.py             # rankings under AICc (k + 1), AICc (k) and the exact likelihood
    python scripts/controls.py            # no-yield and generic Heinz-Casson controls
    python scripts/imitation_map.py run <n>; python scripts/imitation_map.py merge
                                          # no-yield fluids over exponent and window width (Fig. 5b)
    python scripts/likelihood_refit.py <archive name>   # refit under the exact likelihood (Appendix B)
    python scripts/boundary_benchmark.py  # difficult cases against two independent optimizers (Appendix C)
    python scripts/foam_example.py        # the measured foam (Section 3.7)
    python scripts/emulsion_example.py    # six emulsion flow curves of Caggioni et al. 2020 (Section 3.8)
    python scripts/fixed_n_check.py       # window study at a fixed number of points (Section 3.6, about 3 min)
    python scripts/foam_regularized_check.py  # a curve without a yield stress that fits the foam equally well (Section 3.7)
    python scripts/face_check.py          # the one missed minimum of the boundary benchmark against the HC member (Appendix C)
    python scripts/make_all_figures.py    # Figs. 2-9
    python scripts/graphical_abstract.py  # graphical abstract (foam fits and pipe flow)
    python scripts/export_numbers.py      # results/latex/numbers.tex and the tables
    python scripts/verify_numbers.py      # every number stated in words; prints N/N checks

The `fig_*.py` scripts (sharing `style.py`) are run by `make_all_figures.py`, and `export_extended.py` by `export_numbers.py`. The window studies, the random-start comparison and the 20-seed selection table come from `python fivep_fit.py window`, `multistart`, `select` and `dump` with `--seeds 20` (10 for `multistart` and `dump`); they take from minutes to about an hour on one core. `verify_numbers.py` reports 53/53 checks for release v1.0.0. `scripts/digitize_emulsions.py` re-creates the emulsion data from the figure of the source article (not included).

## Tests and tutorial

    python -m pytest tests                  # fits, ranking, flags, pipe flow and its edge cases, foam and emulsion examples
    node tests/test_app.js                  # the browser app gives the same fits as the package (54 checks)
    node tests/test_webapp_features.js      # crossovers, velocity profile, profile interval, perturbation check, LaTeX export, extreme stress scales, chart paths, CSV parser, boundary faces (12 suites)
    python scripts/make_app_reference.py    # regenerate the reference fits for that test
    python notebooks/build_tutorial.py      # rebuild the tutorial, then execute it:
    jupyter nbconvert --to notebook --execute --inplace notebooks/tutorial_yield_stress_family.ipynb

The tutorial derives the consistency determinant and checks the identity that locates its spurious roots, fits single members and the whole family, shows the edge rule and the flag at work on controls without a yield stress, computes pipe flow for the foam, and ends with exercises.

## Licence and citation

Code: MIT (`LICENSE`). Generated data in `results/`, the figures and the text of the notebook: CC BY 4.0 (`DATA_LICENSE.md`). The foam and emulsion data in `data/external/` are digitized from published figures and remain subject to the conditions of the original sources (Ovarlez, Krishan and Cohen-Addad 2010; Caggioni, Trappe and Spicer 2020); cite those papers when you use them. Please cite the paper and this repository (`CITATION.cff`).

Related work: [ktwyw/carreau-yasuda-determinant-fit](https://github.com/ktwyw/carreau-yasuda-determinant-fit) (the same determinant method for the Carreau–Yasuda model), `ktwyw/flow-curve-determinant-fit` (forthcoming: a flow-curve analyzer, Python package and browser app, that ranks the members of this family together with the Generalized Bingham and Carreau–Yasuda families, with the same edge rule and flag) and [ktwyw/hb-centenary-review](https://github.com/ktwyw/hb-centenary-review) (a century of the Herschel–Bulkley model).

## Contact

Yanwei Wang, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan
yanwei.wang@nu.edu.kz · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)
