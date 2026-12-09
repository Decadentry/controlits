import numpy as np
import pytest
import statsmodels.api as sm

from controlits.dgp import PAPER_NS, Scenario, generate, irregular_trend, paper_grid
from controlits.fgls import ar1_fgls, panel_fgls
from controlits.linalg import default_maxlags, ols
from controlits.models import METHODS, NEEDS_X, Options, SeriesData, estimate, estimate_all, pretrend_test
from controlits.performance import performance
from controlits.simulate import options_for, run_cell, run_grid
from controlits.splines import harrell_knots, rcs_basis


@pytest.fixture
def reg():
    rng = np.random.default_rng(0)
    n = 60
    X = np.column_stack([np.ones(n), rng.normal(size=n), np.arange(n) / n])
    e = np.convolve(rng.normal(size=n + 5), np.ones(3) / 3, "same")[:n] * (1 + np.arange(n) / n)
    y = X @ np.array([1.0, 2.0, -0.5]) + e
    return y, X


def test_ols_classical_matches_statsmodels(reg):
    y, X = reg
    f = ols(y, X)
    r = sm.OLS(y, X).fit()
    np.testing.assert_allclose(f.beta, r.params)
    np.testing.assert_allclose(f.se, r.bse)
    assert f.aic() == pytest.approx(r.aic)


def test_ols_hc1_matches_statsmodels(reg):
    y, X = reg
    np.testing.assert_allclose(ols(y, X, "hc1").se, sm.OLS(y, X).fit(cov_type="HC1").bse)


def test_ols_newey_west_matches_statsmodels(reg):
    y, X = reg
    r = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
    np.testing.assert_allclose(ols(y, X, "nw", maxlags=3).se, r.bse)


def test_ols_driscoll_kraay_matches_statsmodels():
    rng = np.random.default_rng(1)
    T = 40
    time = np.tile(np.arange(T), 2)
    X = np.column_stack([np.ones(2 * T), np.repeat([0, 1], T), time / T, rng.normal(size=2 * T)])
    y = X @ np.array([1, 2, 3, 0.5]) + rng.normal(size=2 * T)
    r = sm.OLS(y, X).fit(cov_type="hac-groupsum", cov_kwds={"time": time, "maxlags": 2, "use_correction": "hac"})
    np.testing.assert_allclose(ols(y, X, "dk", time=time, maxlags=2).se, r.bse, rtol=1e-10)


def test_ols_errors():
    X = np.ones((5, 1))
    with pytest.raises(ValueError):
        ols(np.ones(5), X, "bogus")
    with pytest.raises(ValueError):
        ols(np.ones(1), np.ones((1, 1)))
    with pytest.raises(ValueError):
        ols(np.array([1, np.nan, 2, 3]), np.ones((4, 1)))
    with pytest.raises(ValueError):
        ols(np.arange(6.0), np.column_stack([np.ones(6), np.ones(6)]))
    with pytest.raises(ValueError):
        ols(np.arange(6.0), np.ones((6, 1)), "dk")
    with pytest.raises(ValueError):
        ols(np.arange(6.0), np.ones((6, 1)), "nw", time=np.array([0, 0, 1, 1, 2, 2]))
    assert default_maxlags(100) == 4


def test_harrell_knots_and_rcs_linear_tails():
    t = np.arange(100.0)
    k = harrell_knots(t, 4)
    np.testing.assert_allclose(k, np.percentile(t, [5, 35, 65, 95]))
    B = rcs_basis(t, k)
    assert B.shape == (100, 3)
    np.testing.assert_allclose(B[:, 0], t)
    # second derivative is zero beyond the last knot (linear tail)
    tail = B[k[-1] < t]
    assert np.allclose(np.diff(tail[:, 1:], n=2, axis=0), 0, atol=1e-9)
    # zero below the first knot
    assert np.allclose(B[t < k[0], 1:], 0)
    with pytest.raises(ValueError):
        harrell_knots(t, 2)
    with pytest.raises(ValueError):
        rcs_basis(t, k[:2])


def test_ar1_fgls_recovers_rho():
    rng = np.random.default_rng(2)
    n = 400
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + rng.normal()
    X = np.column_stack([np.ones(n), (np.arange(n) >= n // 2).astype(float)])
    y = X @ np.array([1.0, 2.0]) + e
    fit, rho = ar1_fgls(y, X)
    assert rho == pytest.approx(0.7, abs=0.08)
    assert fit.beta[1] == pytest.approx(2.0, abs=1.0)
    # same estimator as statsmodels GLSAR iterative fit up to the first-observation treatment
    g = sm.GLSAR(y, X, rho=1).iterative_fit(maxiter=20)
    assert fit.beta[1] == pytest.approx(g.params[1], abs=0.15)


def test_panel_fgls_runs_and_weights():
    rng = np.random.default_rng(3)
    T = 80
    time = np.tile(np.arange(T), 2)
    D = np.repeat([0.0, 1.0], T)
    X = np.column_stack([np.ones(2 * T), D, time / T])
    y = X @ np.array([1.0, 2.0, 1.0]) + rng.normal(size=2 * T) * np.where(D == 1, 3.0, 0.5)
    fit, info = panel_fgls(y, X, D, time)
    assert info["sigma"][1.0] > info["sigma"][0.0]
    assert np.all(np.isfinite(fit.se))


def _data(**kw):
    sc = Scenario(**kw)
    return generate(120, sc, np.random.default_rng(5))[0]


def test_seriesdata_validation():
    n = 20
    post = (np.arange(n) >= 10).astype(float)
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n - 1), post)
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), np.zeros(n))
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), post[::-1])
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), post, x1=np.ones(n))
    with pytest.raises(ValueError):
        SeriesData(np.r_[np.nan, np.ones(n - 1)], np.ones(n), post)
    with pytest.raises(ValueError):
        SeriesData(np.ones(5), np.ones(5), np.array([0, 0, 1, 1, 1.0]))
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), post * 2)


def test_all_methods_noise_free_exact():
    # with (almost) no noise and parallel trends, every controlled formulation recovers tau
    sc = Scenario(homo_sd=1e-6)
    d = generate(60, sc, np.random.default_rng(1))[0]
    for e in estimate_all(d):
        if e.family in ("CITS", "DiD") or e.method in ("diff_x", "diff_x_t", "diff_x_spline"):
            assert e.tau == pytest.approx(2.0, abs=1e-3), e.method
        if e.family == "Uncontrolled":
            # the common post-interruption confounder (beta_post = 1) biases uncontrolled ITS
            assert e.tau == pytest.approx(3.0, abs=1e-3), e.method


def test_unparallel_did_biased_cits_not():
    sc = Scenario(trend="unparallel", homo_sd=1e-6)
    d = generate(100, sc, np.random.default_rng(2))[0]
    assert estimate(d, "cits_fe_t").tau == pytest.approx(2.0, abs=1e-3)
    assert estimate(d, "diff_x_t").tau == pytest.approx(2.0, abs=1e-3)
    assert abs(estimate(d, "did_fe").tau - 2.0) > 0.5


def test_estimate_unknown_and_missing_x():
    d = _data()
    with pytest.raises(ValueError):
        estimate(d, "nope")
    d2 = SeriesData(d.y1, d.y0, d.post)
    with pytest.raises(ValueError):
        estimate(d2, "diff_x")
    names = [e.method for e in estimate_all(d2)]
    assert not set(names) & NEEDS_X
    assert len(names) == len(METHODS) - len(NEEDS_X)


def test_ci_and_pvalue():
    d = _data()
    e = estimate(d, "did_fe")
    lo, hi = e.ci()
    assert lo < e.tau < hi
    assert 0 <= e.pvalue() <= 1
    f = estimate(d, "cits_fgls_t")
    assert not np.isfinite(f.df)
    assert f.ci()[0] < f.tau


def test_spline_knot_options():
    d = _data()
    e = estimate(d, "diff_x_spline", Options(knots=4))
    assert e.extra["knots"] == 4
    e2 = estimate(d, "diff_x_spline", Options(knot_placement="interruption", knots=3))
    assert e2.extra["knots"] == 3
    with pytest.raises(ValueError):
        Options(knot_placement="middle")


def test_diff_hac_option_changes_se_only():
    d = _data(rho=0.7)
    a = estimate(d, "diff_x", Options())
    b = estimate(d, "diff_x", Options(diff_hac=True))
    assert a.tau == pytest.approx(b.tau)
    assert a.se != pytest.approx(b.se)


def test_pretrend_test_detects_divergence():
    flat = pretrend_test(_data(homo_sd=0.05))
    div = pretrend_test(_data(trend="unparallel", homo_sd=0.05, beta_x=0.0))
    assert div["p"] < 0.01
    assert div["slope"] > 0
    assert flat["n_pre"] == 60


def test_dgp_properties():
    assert len(paper_grid()) == 12 and len(paper_grid(False)) == 6
    assert PAPER_NS[0] == 24 and PAPER_NS[-1] == 312
    rng = np.random.default_rng(0)
    d, m = generate(40, Scenario(variance="het_ctl"), rng)
    assert d.post.sum() == 20
    np.testing.assert_allclose(irregular_trend(np.array([0.0, 0.5])), [0.0, -1.0], atol=1e-12)
    dp, _ = generate(40, Scenario(outcome="poisson"), rng)
    assert np.all(dp.y1 == np.round(dp.y1))
    with pytest.raises(ValueError):
        generate(40, Scenario(outcome="poisson", rho=0.5), rng)
    for bad in ({"variance": "x"}, {"trend": "x"}, {"rho": 1.0}, {"outcome": "x"}):
        with pytest.raises(ValueError):
            Scenario(**bad)
    with pytest.raises(ValueError):
        generate(5, Scenario(), rng)


def test_heteroscedastic_variance_ordering():
    rng = np.random.default_rng(4)
    d, m = generate(2000, Scenario(variance="het_int"), rng)
    r1 = d.y1 - m["m1"]
    r0 = d.y0 - m["m0"]
    assert r1.std() > 1.5 * r0.std()


def test_performance_measures():
    rng = np.random.default_rng(0)
    th = 2 + rng.normal(0, 1, 4000)
    se = np.ones(4000)
    p = performance(th, se, th - 1.96, th + 1.96, 2.0)
    assert abs(p["bias"]) < 4 * p["mcse_bias"]
    assert p["coverage"] == pytest.approx(0.95, abs=0.015)
    assert p["se_ratio"] == pytest.approx(1.0, abs=0.05)
    with pytest.raises(ValueError):
        performance(np.array([np.nan]), np.array([1.0]), np.array([0.0]), np.array([1.0]), 0)


def test_run_cell_and_grid_reproducible():
    sc = Scenario()
    a = run_cell(sc, 24, 20, 7, methods=["did_fe", "diff_x"])
    b = run_cell(sc, 24, 20, 7, methods=["did_fe", "diff_x"])
    assert a["methods"]["did_fe"]["bias"] == b["methods"]["did_fe"]["bias"]
    g = run_grid([sc], [24, 32], 5, methods=["diff"], workers=1)
    assert [c["n"] for c in g] == [24, 32]
    with pytest.raises(ValueError):
        run_cell(sc, 24, 1, 0)
    with pytest.raises(ValueError):
        run_cell(sc, 24, 5, 0, methods=["bogus"])
    assert options_for(Scenario(variance="het_int", rho=0.7)).robust
    assert options_for(Scenario(rho=0.7)).ar1_single


def test_time_origin_and_unit_do_not_change_estimates():
    d = generate(40, Scenario(variance="het_int", trend="unparallel"), np.random.default_rng(9))[0]
    big = SeriesData(d.y1, d.y0, d.post, x1=d.x1, x0=d.x0, time=1.7e9 + 604800.0 * np.arange(40))
    for a, b in zip(estimate_all(d), estimate_all(big), strict=True):
        assert a.tau == pytest.approx(b.tau, rel=1e-8, abs=1e-8), a.method
        assert a.se == pytest.approx(b.se, rel=1e-8), a.method
    assert pretrend_test(d)["slope"] == pytest.approx(pretrend_test(big)["slope"])


def test_time_must_be_sorted_and_equally_spaced_and_enough_post_points():
    n = 20
    post = (np.arange(n) >= 10).astype(float)
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), post, time=np.r_[0:10, 100:110])
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), post, time=np.arange(n)[::-1])
    with pytest.raises(ValueError):
        SeriesData(np.ones(n), np.ones(n), (np.arange(n) >= 18).astype(float))
    with pytest.raises(ValueError):
        Options(knots=2)


def test_estimate_all_skips_failing_methods():
    d = _data()
    flat = SeriesData(d.y1, np.full(d.n, 3.0), d.post)
    fails = {}
    est = estimate_all(flat, failures=fails)
    assert est and "ctrl_cov" in fails


def test_cli_analyse_edge_cases(tmp_path):
    from controlits.cli import main

    d = _data()
    lines = ["﻿week,a,b"] + [f"{i},{d.y1[i]},{d.y0[i]}" for i in range(d.n)]
    f = tmp_path / "s.csv"
    f.write_text("\n".join(lines), encoding="utf-8")
    out = tmp_path / "o.json"
    assert (
        main(
            ["analyse", str(f), "--time", "week", "--treated", "a", "--control", "b", "--interruption", "60", "--json", str(out)]
        )
        == 0
    )
    assert out.exists()
    short = tmp_path / "short.csv"
    short.write_text("week,a,b\n1,2,3\n2,3\n", encoding="utf-8")
    assert main(["analyse", str(short), "--time", "week", "--treated", "a", "--control", "b", "--interruption", "2"]) == 2
    one = tmp_path / "one.csv"
    one.write_text("week,a,b\n1,2,3\n", encoding="utf-8")
    assert main(["analyse", str(one), "--time", "week", "--treated", "a", "--control", "b", "--interruption", "1"]) == 2
