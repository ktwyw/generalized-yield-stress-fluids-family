"""Tests of the start-free fit, the ranking with the ambiguity flag, and pipe flow."""

import math
from pathlib import Path

import numpy as np
import pytest

import yieldfamily as yf
from yieldfamily import core

ROOT = Path(__file__).resolve().parents[1]
GD = np.geomspace(0.01, 1000.0, 41)
SPEC = {s["key"]: s for s in core.MODELS if not (s["key"] == "T0" and s["m_range"][0] < 0)}


@pytest.mark.parametrize("key, p", [
    ("5P", (5.0, 0.10, 1.0, 0.5, 0.20)),
    ("GC", (5.0, 0.0, 1.5, 0.6, 0.30)),
    ("GB", (5.0, 0.05, 4.0, 1.0, 0.35)),
    ("HB", (5.0, 0.0, 2.0, 1.0, 0.40)),
    ("CTS", (5.0, 0.05, 0.8, 1.0, 0.5)),
    ("T0", (0.0, 0.10, 2.0, 0.6, 0.25)),
    ("HC", (5.0, 0.10, 0.0, 0.5, 0.5)),
    ("MB", (5.0, 0.05, 1e-4, 1.0, 2.0)),
])
def test_exact_recovery(key, p):
    """Noise-free data of a member give back its parameters without starting values."""
    r = core.fit_model(GD, core.tau5p(GD, *p), SPEC[key])
    for name, v in zip(core.NAMES, p):
        if v != 0:
            assert r[name] == pytest.approx(v, rel=1e-6), name


def test_carreau_yasuda_branch():
    """The tau0 = 0 member with m < 0 recovers a Carreau-Yasuda curve with eta_inf = 0."""
    eta0, lam, a, ncy = 100.0, 1.0, 2.0, 0.3
    spec = next(s for s in core.MODELS if s["key"] == "T0" and s["m_range"][0] < 0)
    r = core.fit_model(GD, core.tau_cy0(GD, eta0, lam, a, ncy), spec)
    assert r["eta0"] == pytest.approx(eta0, rel=1e-6)
    assert r["lam"] == pytest.approx(lam, rel=1e-6)
    assert r["n_cy"] == pytest.approx(ncy, rel=1e-6)


def test_aicc_counts_the_variance():
    """AICc uses k + 1 parameters: k constitutive ones and the error variance."""
    S, N, k = 0.01, 30, 3
    kk = k + 1
    assert core.aicc_score(S, N, k) == pytest.approx(
        N * math.log(S / N) + 2 * kk + 2 * kk * (kk + 1) / (N - kk - 1))


def test_noisy_herschel_bulkley_is_selected():
    rng = np.random.default_rng(1)
    gd = np.geomspace(0.01, 100.0, 33)
    tau = core.tau5p(gd, 10.0, 0.0, 3.0, 1.0, 0.5) * (1 + 0.01 * rng.standard_normal(gd.size))
    res = yf.analyze(gd, tau)
    assert not res["flag"]
    hb = next(f for f in res["fits"] if f["model"] == "HB")
    assert hb["dAICc"] < 2
    assert hb["tau0"] == pytest.approx(10.0, rel=0.05)


def test_flag_on_the_no_yield_control():
    """Control of the paper (Sec. 3.4): tau^0.5 = (0.1 gdot)^0.5 + gdot^0.03, no yield
    stress, 41 rates over five decades, 3% noise, seeds 0-19.  The edge rule picks a
    member with a yield stress in 19 of 20; the flag fires in 15 of 20."""
    gd = np.geomspace(0.01, 1000.0, 41)
    flags, yield_picks = 0, 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tau = core.tau5p(gd, 0.0, 0.10, 1.0, 0.5, 0.03) * (1 + 0.03 * rng.standard_normal(gd.size))
        res = yf.analyze(gd, tau)
        flags += res["flag"]
        yield_picks += res["winner"]["model"] not in ("T0",)
    assert flags == 15
    assert yield_picks == 19


def test_pipe_flow_bingham_buckingham_reiner():
    """Bingham fluid: 4Q/(pi R^3) = (tw/mu_p)(1 - 4/3 phi + 1/3 phi^4), phi = tau0/tw."""
    tau0, mup = 5.0, 0.2
    fit = dict(A=tau0, B=mup, C=0.0, m=1.0, n=float("nan"))
    tw = np.array([6.0, 10.0, 40.0])
    phi = tau0 / tw
    exact = tw / mup * (1 - 4 / 3 * phi + phi ** 4 / 3)
    assert np.allclose(yf.pipe_flow(fit, tw), exact, rtol=2e-3)


def test_pipe_flow_power_law():
    """Power-law fluid tau = K gdot^n: 4Q/(pi R^3) = 4n/(3n+1) (tw/K)^(1/n)."""
    K, n = 2.0, 0.5
    fit = dict(A=0.0, B=0.0, C=K, m=1.0, n=n)
    tw = np.array([3.0, 10.0])
    exact = 4 * n / (3 * n + 1) * (tw / K) ** (1 / n)
    assert np.allclose(yf.pipe_flow(fit, tw), exact, rtol=2e-3)


def test_foam_example_selects_herschel_bulkley():
    """The measured foam of the paper (Sec. 3.7): HB is selected and no flag is raised."""
    gd, tau = yf.load_csv(ROOT / "data" / "external" / "foam_sles_fig3b_digitized.csv")
    res = yf.analyze(gd, tau)
    assert res["winner"]["model"] == "HB"
    assert res["winner"]["tau0"] == pytest.approx(30.7, abs=0.05)
    assert not res["flag"]


def test_bound_and_non_monotone_flags():
    """An exponent on the upper bound of the search is flagged and the message warns
    (emulsion of Caggioni et al. 2020, 75 wt.% at 30 C; paper Sec. 3.8); a
    Carreau-Yasuda-branch fit with n_CY < 0 is flagged as non-monotone."""
    import csv
    from pathlib import Path
    import numpy as np
    import yieldfamily as yf
    from yieldfamily import core
    path = Path(__file__).resolve().parents[1] / "data" / "external" / "caggioni2020_fig1_digitized.csv"
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")][1:]
    g, t = np.array([(float(r[3]), float(r[4])) for r in rows if r[0] == "75" and r[1] == "30"]).T
    res = yf.analyze(g, t)
    assert res["winner"]["model"] == "5P" and "n at bound" in res["winner"]["flags"]
    assert "Caution" in res["message"]
    gd = np.geomspace(1e-2, 1e3, 41)
    tau = core.tau_cy0(gd, 100.0, 1.0, 2.0, -0.2)       # stress falls at high rates
    spec = [m for m in core.MODELS if m["key"] == "T0"][0]
    fits = [f for f in core.fit_family(gd, tau, keep_edge=True) if f["model"] == "T0"]
    assert fits and fits[0]["m"] < 0 and fits[0]["n_cy"] < 0 and "non-monotone" in fits[0]["flags"]


def test_pipe_flow_beyond_default_grid():
    """Wall stresses above tau(1e4 1/s) are integrated on an extended grid: the flow rate
    keeps rising with the wall stress and matches the Bingham formula."""
    import numpy as np
    import yieldfamily as yf
    soft = dict(A=1.0, B=0.001, C=0.5, m=1.0, n=0.3)
    q = yf.pipe_flow(soft, [15.0, 20.0, 50.0, 200.0])
    assert np.all(np.diff(q) > 0)
    bing = dict(A=5.0, B=1e-4, C=0.0, m=1.0, n=float("nan"))
    tw = np.array([6.0, 50.0]); phi = 5.0 / tw
    assert np.allclose(yf.pipe_flow(bing, tw), tw / 1e-4 * (1 - 4 / 3 * phi + phi ** 4 / 3), rtol=2e-3)


def test_load_csv_with_comments_and_named_columns(tmp_path):
    """Comment lines before the header are skipped, and named columns are found
    (the two data files of the repository)."""
    from pathlib import Path
    import yieldfamily as yf
    from yieldfamily import core
    ext = Path(__file__).resolve().parents[1] / "data" / "external"
    g, t = yf.load_csv(ext / "foam_sles_fig3b_digitized.csv")
    assert g.size == 152 and 0.02 < g.min() < 0.03 and 30 < t.min() < 40
    g2, t2 = core._read_two_columns(ext / "foam_sles_fig3b_digitized.csv")
    assert g2.size == 152
    g, t = yf.load_csv(ext / "caggioni2020_fig1_digitized.csv")
    assert g.size == 126 and g.min() == 1.0 and g.max() == 100.0 and t.min() > 5
    p = tmp_path / "plain.csv"
    p.write_text("0.1, 5.5\n1, 7.0\n10, 12.0\n")
    g, t = yf.load_csv(p)
    assert list(g) == [0.1, 1.0, 10.0] and list(t) == [5.5, 7.0, 12.0]


def test_flag_needs_the_edge_n_to_zero():
    """A pure power law raises no flag, and a member whose constant term vanished
    reports a yield stress of exactly zero."""
    import numpy as np
    import yieldfamily as yf
    gd = np.geomspace(1e-2, 1e3, 41)
    res = yf.analyze(gd, 2.0 * gd ** 0.5)
    assert not res["flag"]
    for f in res["fits"]:
        if "tau0=0" in f["flags"]:
            assert f["tau0"] == 0.0


def test_pipe_flow_edge_cases():
    """No wall stresses, a non-monotone curve and a very steep curve are handled without error."""
    import warnings
    import numpy as np
    import yieldfamily as yf
    soft = dict(A=1.0, B=0.001, C=0.5, m=1.0, n=0.3)
    assert yf.pipe_flow(soft, []).size == 0
    cy = dict(A=0.0, B=100.0 ** -2.0, C=100.0 ** -2.0, m=-2.0, n=1.0)     # n_CY = -0.5: stress has a maximum
    q = yf.pipe_flow(cy, [1.0, 1e6])
    assert q[0] > 0 and np.isnan(q[1])
    steep = dict(A=1.0, B=0.0, C=1.0, m=0.1, n=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = yf.pipe_flow(steep, [10.0, 1e40])
    assert q[0] > 0 and np.all(np.isfinite(q))


def test_zero_residual_nan_validation_and_csv_delimiters(tmp_path):
    """Exact zero-residual plateaus, NaN/Inf rejection, delimiter sniffing and CY mu_p=0 guard."""
    gd = np.geomspace(0.1, 100.0, 15)
    res_const = yf.analyze(gd, np.full_like(gd, 10.0))
    assert res_const["winner"]["k"] == 3
    assert res_const["winner"]["tau0"] == pytest.approx(10.0, rel=1e-6)
    assert all(math.isfinite(f["AICc"]) and math.isfinite(f["dAICc"]) for f in res_const["fits"])

    with pytest.raises(ValueError):
        yf.analyze(gd, np.where(gd == gd[3], np.nan, 10.0 + gd))
    with pytest.raises(ValueError):
        yf.analyze(np.where(gd == gd[3], np.inf, gd), 10.0 + gd)

    res_dec = yf.analyze(gd, 20.0 * gd ** (-0.3))
    assert "non-monotone" in res_dec["winner"]["flags"]
    assert "lam" not in res_dec["winner"]

    p_semi = tmp_path / "semi.csv"
    p_semi.write_text("index;temp_rate;shear_rate;stress_Pa\n1;0;0.1;5.2\n2;0;1.0;nan\n3;0;10.0;12.0\n", encoding="utf-8")
    g, t = yf.load_csv(p_semi)
    assert list(g) == [0.1, 10.0] and list(t) == [5.2, 12.0]

    with pytest.raises(ValueError):
        yf.analyze(np.array([1.0] * 5 + [10.0] * 5), np.linspace(5.0, 12.0, 10))

    tau_hb = 5.0 + 2.0 * gd ** 0.4
    for sc in (1e-40, 1e40):
        r_sc = yf.analyze(gd, sc * tau_hb)
        assert r_sc["winner"]["model"] == "HB"
        assert r_sc["winner"]["tau0"] == pytest.approx(5.0 * sc, rel=1e-5)


