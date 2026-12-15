"""yieldfamily: start-free fitting of the five-parameter yield-stress model family.

    tau^m = tau0^m + (mu_p * gdot)^m + K * gdot^n

Members: 5P, generalized Casson (GC; Shul'man, Ofoli et al.), generalized
Bingham (GB), tau0 = 0 (T0; Sisko at m = 1, Carreau-Yasuda with eta_inf = 0 for
m < 0), Heinz-Casson (HC), Herschel-Bulkley (HB), modified Bingham (MB) and the
model of Caggioni et al. (CTS).

    >>> import yieldfamily as yf
    >>> res = yf.analyze(gd, tau)
    >>> print(yf.table(res)); print(res["message"])
"""

from .core import (MODELS, NAMES, aicc_score, fit_5p, fit_family, fit_model,  # noqa: F401
                   tau5p)
from .analysis import analyze, load_csv, on_edge, pipe_flow, predict, table  # noqa: F401

__version__ = "1.0.0"
