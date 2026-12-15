# Data

`external/foam_sles_fig3b_digitized.csv` holds 152 points (shear rate in 1/s, shear stress in Pa) of a liquid foam, digitized from the published vector markers of Fig. 3b of

> G. Ovarlez, K. Krishan and S. Cohen-Addad, Investigation of shear banding in three-dimensional foams, EPL 91 (2010) 68005, https://doi.org/10.1209/0295-5075/91/68005 (inspected version arXiv:1007.4133v2).

The column `group` gives the marker shape, which identifies an acquisition series; `x_pt` and `y_pt` are the marker coordinates on the page. These are plot-derived values, not the original rheometer or MRI data, and carry no experimental uncertainty. `external/foam_digitization_provenance.json` records the source file (SHA-256), page, axis calibration and counts per series. The same digitization is archived in [ktwyw/hb-centenary-review](https://github.com/ktwyw/hb-centenary-review).

`external/caggioni2020_fig1_digitized.csv` holds six flow curves (21 shear rates from 1 to 100 1/s each, stress in Pa) of concentrated oil-in-water emulsions (75 and 85 wt.% oil at 20, 30 and 40 °C), digitized from the raster image of Fig. 1 of

> M. Caggioni, V. Trappe and P. T. Spicer, Variations of the Herschel–Bulkley exponent reflecting contributions of the viscous continuous phase to the shear rate-dependent stress of soft glassy materials, J. Rheol. 64 (2020) 413–422, https://doi.org/10.1122/1.5120633.

Only the filled symbols (the range the source fitted) were read. The rates are the logarithmic grid of the measurement; the stresses come from marker centres located by matching rendered marker shapes to the image (`scripts/digitize_emulsions.py`, which needs the figure extracted from the article PDF; the image is not redistributed). The column `eta_sol_Pa_s` gives the viscosity of the continuous phase from Table I of the source. `external/caggioni2020_fig1_provenance.json` records the image checksum, axis calibration and two checks: Herschel–Bulkley exponents refitted to the digitized points agree with Table I of the source within 0.02, and the plotted fit lines agree with the tabulated parameters within 1–3 per cent. The reading accuracy is about half a pixel, or 0.5 per cent in stress.

All data in `external/` remain subject to the conditions of their original sources and are redistributed here only so that Sections 3.7 and 3.8 of the paper can be reproduced; please cite the original papers when you use them.
