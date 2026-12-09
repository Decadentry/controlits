"""Model formulations for including a control series in segmented regression.

The 21 formulations follow Table 2 of Manca, Mackay and Lewsey (J Eval Clin
Pract 2026; doi:10.1111/jep.70466), for one intervention and one control
series with a change in level only:

1. CITS segmented regression on the stacked panel (group-specific trends):
   ``cits_fe_t``, ``cits_dk_t``, ``cits_fe_spline``, ``cits_fgls_t``.
2. Difference-in-differences segmented regression (common trend):
   ``did_fe``, ``did_fe_t``, ``did_dk_t``, ``did_fe_spline``, ``did_fgls_t``.
3. ITS of the difference between the series (intervention minus control):
   ``diff``, ``diff_x``, ``diff_t``, ``diff_x_t``, ``diff_spline``, ``diff_x_spline``.
4. ITS of the intervention series with the control series as a covariate:
   ``ctrl_cov``, ``ctrl_cov_t``, ``ctrl_cov_spline``.
5. Uncontrolled ITS of the intervention series: ``its``, ``its_t``, ``its_spline``.

Every formulation estimates the same target: the post-interruption change in
level of the intervention series relative to the counterfactual (``tau``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .fgls import ar1_fgls, panel_fgls
from .linalg import Fit, ols
from .splines import harrell_knots, rcs_basis


@dataclass
class SeriesData:
    """Two aligned series observed at equally spaced time points.

    ``post`` is 1 from the first post-interruption time point onwards.
    ``x1``/``x0`` are optional observed covariates of the intervention and
    control series.
    """

    y1: np.ndarray
    y0: np.ndarray
    post: np.ndarray
    x1: np.ndarray | None = None
    x0: np.ndarray | None = None
    time: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.y1 = np.asarray(self.y1, dtype=float)
        self.y0 = np.asarray(self.y0, dtype=float)
        self.post = np.asarray(self.post, dtype=float)
        n = self.y1.size
        if self.y0.size != n or self.post.size != n:
            raise ValueError("y1, y0 and post must have the same length")
        if not set(np.unique(self.post)).issubset({0.0, 1.0}):
            raise ValueError("post must be 0/1")
        if self.post.sum() == 0 or self.post.sum() == n:
            raise ValueError("need at least one pre- and one post-interruption time point")
        if np.any(np.diff(self.post) < 0):
            raise ValueError("post must be 0 before and 1 after a single interruption")
        if (self.x1 is None) != (self.x0 is None):
            raise ValueError("give both x1 and x0 or neither")
        if self.x1 is not None:
            self.x1 = np.asarray(self.x1, dtype=float)
            self.x0 = np.asarray(self.x0, dtype=float)
            if self.x1.size != n or self.x0.size != n:
                raise ValueError("x1 and x0 must match the series length")
        self.time = np.arange(n, dtype=float) if self.time is None else np.asarray(self.time, dtype=float)
        if self.time.size != n:
            raise ValueError("time must match the series length")
        if not np.all(np.isfinite(self.time)):
            raise ValueError("time contains missing or non-finite values")
        steps = np.diff(self.time)
        if np.any(steps <= 0):
            raise ValueError("time must be strictly increasing (sort the rows by time)")
        if not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
            raise ValueError("time points must be equally spaced")
        arrays = [self.y1, self.y0, self.time] + ([self.x1, self.x0] if self.x1 is not None else [])
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("series contain missing or non-finite values")
        if n < 8:
            raise ValueError("need at least 8 time points")
        if self.post.sum() < 3 or (n - self.post.sum()) < 3:
            raise ValueError("need at least 3 pre- and 3 post-interruption time points")
        # internal time index 0, 1, ..., n-1: estimates do not depend on the origin or unit of time
        self.tindex = np.arange(n, dtype=float)

    @property
    def n(self) -> int:
        return self.y1.size

    @property
    def has_x(self) -> bool:
        return self.x1 is not None

    @property
    def interruption_time(self) -> float:
        """Interruption on the internal time index (0, 1, ..., n-1)."""
        return float(self.tindex[np.argmax(self.post > 0)])


@dataclass
class Options:
    """Estimation options.

    robust: White (HC1) standard errors for every formulation without its own
        error model (the paper's rule for heteroscedastic scenarios).
    ar1_single: AR(1) FGLS for the single-series formulations (uncontrolled
        ITS, control as covariate) - the paper's rule for autocorrelated scenarios.
    diff_hac: Newey-West standard errors for the ITS of the difference
        (extension, not in the paper).
    knots: number of spline knots (3-7), or None to choose 3, 4 or 5 by AIC.
    knot_placement: "harrell" (default percentiles) or "interruption"
        (outer knots at Harrell's 10th/90th percentiles, one knot at the
        interruption; extension discussed in the paper's limitations).
    """

    robust: bool = False
    ar1_single: bool = False
    diff_hac: bool = False
    knots: int | None = None
    knot_placement: str = "harrell"
    knot_candidates: tuple[int, ...] = (3, 4, 5)
    maxlags: int | None = None

    def __post_init__(self) -> None:
        if self.knot_placement not in ("harrell", "interruption"):
            raise ValueError("knot_placement must be 'harrell' or 'interruption'")
        allowed = {3, 4, 5, 6, 7}
        if self.knots is not None and self.knots not in allowed:
            raise ValueError("knots must be 3-7 or None")
        if not self.knot_candidates or not set(self.knot_candidates) <= allowed:
            raise ValueError("knot_candidates must be a non-empty subset of 3-7")


@dataclass
class Estimate:
    method: str
    family: str
    tau: float
    se: float
    df: float  # np.inf = normal reference
    extra: dict = field(default_factory=dict)

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        q = stats.norm.ppf(0.5 + level / 2) if not np.isfinite(self.df) else stats.t.ppf(0.5 + level / 2, self.df)
        return self.tau - q * self.se, self.tau + q * self.se

    def pvalue(self) -> float:
        if not self.se > 0:
            return float("nan")
        z = self.tau / self.se
        if not np.isfinite(self.df):
            return float(2 * stats.norm.sf(abs(z)))
        return float(2 * stats.t.sf(abs(z), self.df))


# ---------------------------------------------------------------- helpers


def _knots_for(time: np.ndarray, k: int, placement: str, t_int: float) -> np.ndarray:
    if placement == "harrell":
        return harrell_knots(time, k)
    outer = np.percentile(time, [10.0, 90.0])
    if k == 3:
        knots = np.array([outer[0], t_int, outer[1]])
    else:
        # interior knots at Harrell percentiles, the one closest to the interruption moved onto it
        knots = harrell_knots(time, k)
        j = 1 + int(np.argmin(np.abs(knots[1:-1] - t_int)))
        knots[j] = t_int
        knots = np.sort(knots)
    if np.unique(knots).size < knots.size:
        raise ValueError("interruption coincides with an outer knot")
    return knots


def _spline_fit(
    build: Callable[[np.ndarray | None], tuple[np.ndarray, np.ndarray]],
    time_vals: np.ndarray,
    t_int: float,
    opts: Options,
    fitter: Callable[[np.ndarray, np.ndarray], Fit],
) -> tuple[Fit, int]:
    """Fit with an RCS of time; choose the knot number by AIC unless fixed."""
    cands = (opts.knots,) if opts.knots is not None else opts.knot_candidates
    best: tuple[float, Fit, int] | None = None
    for k in cands:
        try:
            knots = _knots_for(time_vals, k, opts.knot_placement, t_int)
        except ValueError:
            continue
        y, X = build(knots)
        if X.shape[0] <= X.shape[1] + 1:
            continue
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        # knot selection on the OLS log-likelihood
        aic = ols(y, X).aic()
        if best is None or aic < best[0]:
            best = (aic, None, k)  # type: ignore[assignment]
    if best is None:
        raise ValueError("no admissible spline specification (series too short?)")
    k = best[2]
    knots = _knots_for(time_vals, k, opts.knot_placement, t_int)
    y, X = build(knots)
    return fitter(y, X), k


def _est(method: str, family: str, fit: Fit, j: int, df: float | None = None, **extra) -> Estimate:
    return Estimate(method, family, float(fit.beta[j]), float(fit.se[j]), float(fit.df_resid if df is None else df), dict(extra))


# ------------------------------------------------------- panel (CITS / DiD)


def _panel(d: SeriesData):
    n = d.n
    y = np.concatenate([d.y0, d.y1])
    D = np.concatenate([np.zeros(n), np.ones(n)])
    post = np.concatenate([d.post, d.post])
    time = np.concatenate([d.tindex, d.tindex])
    x = np.concatenate([d.x0, d.x1]) if d.has_x else None
    return y, D, post, time, x


def _panel_design(d: SeriesData, trend: str, group_trend: bool, knots: np.ndarray | None = None):
    y, D, post, time, x = _panel(d)
    tc = time - time.mean()
    cols = [np.ones_like(y), D]
    if x is not None:
        cols.append(x)
    cols.append(post)
    if trend == "linear":
        cols.append(tc)
    elif trend == "spline":
        assert knots is not None
        cols.extend(rcs_basis(time, knots).T)
    cols.append(D * post)  # tau
    j_tau = len(cols) - 1
    if group_trend:
        cols.append(D * tc)
    return y, np.column_stack(cols), j_tau, time


def _panel_cov(opts: Options) -> str:
    return "hc1" if opts.robust else "classical"


def cits_fe_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, _ = _panel_design(d, "linear", True)
    return _est("cits_fe_t", "CITS", ols(y, X, _panel_cov(o)), j)


def cits_dk_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, time = _panel_design(d, "linear", True)
    return _est("cits_dk_t", "CITS", ols(y, X, "dk", time=time, maxlags=o.maxlags), j, df=d.n - 1)


def cits_fe_spline(d: SeriesData, o: Options) -> Estimate:
    jt = {}

    def build(knots):
        y, X, j, _ = _panel_design(d, "spline", True, knots)
        jt["j"] = j
        return y, X

    fit, k = _spline_fit(build, d.tindex, d.interruption_time, o, lambda y, X: ols(y, X, _panel_cov(o)))
    return _est("cits_fe_spline", "CITS", fit, jt["j"], knots=k)


def cits_fgls_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, time = _panel_design(d, "linear", True)
    panel = X[:, 1]
    fit, info = panel_fgls(y, X, panel, time)
    return _est("cits_fgls_t", "CITS", fit, j, df=np.inf)


def did_fe(d: SeriesData, o: Options) -> Estimate:
    y, X, j, _ = _panel_design(d, "none", False)
    return _est("did_fe", "DiD", ols(y, X, _panel_cov(o)), j)


def did_fe_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, _ = _panel_design(d, "linear", False)
    return _est("did_fe_t", "DiD", ols(y, X, _panel_cov(o)), j)


def did_dk_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, time = _panel_design(d, "linear", False)
    return _est("did_dk_t", "DiD", ols(y, X, "dk", time=time, maxlags=o.maxlags), j, df=d.n - 1)


def did_fe_spline(d: SeriesData, o: Options) -> Estimate:
    jt = {}

    def build(knots):
        y, X, j, _ = _panel_design(d, "spline", False, knots)
        jt["j"] = j
        return y, X

    fit, k = _spline_fit(build, d.tindex, d.interruption_time, o, lambda y, X: ols(y, X, _panel_cov(o)))
    return _est("did_fe_spline", "DiD", fit, jt["j"], knots=k)


def did_fgls_t(d: SeriesData, o: Options) -> Estimate:
    y, X, j, time = _panel_design(d, "linear", False)
    fit, _ = panel_fgls(y, X, X[:, 1], time)
    return _est("did_fgls_t", "DiD", fit, j, df=np.inf)


# ------------------------------------------------------------ single series


def _single_design(y: np.ndarray, d: SeriesData, extra: list[np.ndarray], trend: str, knots=None):
    tc = d.tindex - d.tindex.mean()
    cols = [np.ones(d.n), d.post]  # tau is column 1
    cols.extend(extra)
    if trend == "linear":
        cols.append(tc)
    elif trend == "spline":
        cols.extend(rcs_basis(d.tindex, knots).T)
    return y, np.column_stack(cols)


def _diff_cov(o: Options) -> str:
    if o.diff_hac:
        return "nw"
    return "hc1" if o.robust else "classical"


def _diff(d: SeriesData, o: Options, use_x: bool, trend: str, name: str) -> Estimate:
    if use_x and not d.has_x:
        raise ValueError(f"{name} needs covariates x1/x0")
    yd = d.y1 - d.y0
    extra = [d.x1 - d.x0] if use_x else []
    cov = _diff_cov(o)

    def fitter(y, X):
        return ols(y, X, cov, maxlags=o.maxlags)

    if trend == "spline":
        fit, k = _spline_fit(lambda kn: _single_design(yd, d, extra, "spline", kn), d.tindex, d.interruption_time, o, fitter)
        return _est(name, "Diff", fit, 1, knots=k)
    y, X = _single_design(yd, d, extra, trend)
    return _est(name, "Diff", fitter(y, X), 1)


def diff(d, o):
    return _diff(d, o, False, "none", "diff")


def diff_x(d, o):
    return _diff(d, o, True, "none", "diff_x")


def diff_t(d, o):
    return _diff(d, o, False, "linear", "diff_t")


def diff_x_t(d, o):
    return _diff(d, o, True, "linear", "diff_x_t")


def diff_spline(d, o):
    return _diff(d, o, False, "spline", "diff_spline")


def diff_x_spline(d, o):
    return _diff(d, o, True, "spline", "diff_x_spline")


def _single(d: SeriesData, o: Options, with_control: bool, trend: str, name: str, family: str) -> Estimate:
    extra = []
    if with_control:
        extra.append(d.y0)
    if d.has_x:
        extra.append(d.x1)

    def fitter(y, X):
        if o.ar1_single:
            fit, _ = ar1_fgls(y, X, cov_type="hc1" if o.robust else "classical")
            return fit
        return ols(y, X, "hc1" if o.robust else "classical")

    if trend == "spline":
        fit, k = _spline_fit(lambda kn: _single_design(d.y1, d, extra, "spline", kn), d.tindex, d.interruption_time, o, fitter)
        return _est(name, family, fit, 1, knots=k)
    y, X = _single_design(d.y1, d, extra, trend)
    return _est(name, family, fitter(y, X), 1)


def ctrl_cov(d, o):
    return _single(d, o, True, "none", "ctrl_cov", "ControlCovariate")


def ctrl_cov_t(d, o):
    return _single(d, o, True, "linear", "ctrl_cov_t", "ControlCovariate")


def ctrl_cov_spline(d, o):
    return _single(d, o, True, "spline", "ctrl_cov_spline", "ControlCovariate")


def its(d, o):
    return _single(d, o, False, "none", "its", "Uncontrolled")


def its_t(d, o):
    return _single(d, o, False, "linear", "its_t", "Uncontrolled")


def its_spline(d, o):
    return _single(d, o, False, "spline", "its_spline", "Uncontrolled")


METHODS: dict[str, Callable[[SeriesData, Options], Estimate]] = {
    "cits_fe_t": cits_fe_t,
    "cits_dk_t": cits_dk_t,
    "cits_fe_spline": cits_fe_spline,
    "cits_fgls_t": cits_fgls_t,
    "did_fe": did_fe,
    "did_fe_t": did_fe_t,
    "did_dk_t": did_dk_t,
    "did_fe_spline": did_fe_spline,
    "did_fgls_t": did_fgls_t,
    "diff": diff,
    "diff_x": diff_x,
    "diff_t": diff_t,
    "diff_x_t": diff_x_t,
    "diff_spline": diff_spline,
    "diff_x_spline": diff_x_spline,
    "ctrl_cov": ctrl_cov,
    "ctrl_cov_t": ctrl_cov_t,
    "ctrl_cov_spline": ctrl_cov_spline,
    "its": its,
    "its_t": its_t,
    "its_spline": its_spline,
}

NEEDS_X = {"diff_x", "diff_x_t", "diff_x_spline"}

# Labels used in the paper's Table 2 / figures
PAPER_LABELS = {
    "cits_fe_t": "CITS Panel FE T (1.1)",
    "cits_dk_t": "CITS DK T (1.2)",
    "cits_fe_spline": "CITS Panel FE splnT (1.3)",
    "cits_fgls_t": "CITS FGLS T (1.4)",
    "did_fe": "DiD Panel FE (2.1)",
    "did_fe_t": "DiD Panel FE T (2.2)",
    "did_dk_t": "DiD DK T (2.3)",
    "did_fe_spline": "DiD splnT (2.4)",
    "did_fgls_t": "DiD FGLS T (2.5)",
    "diff": "Diff (3.1)",
    "diff_x": "Diff X (3.2)",
    "diff_t": "Diff T (3.3)",
    "diff_x_t": "Diff X T (3.4)",
    "diff_spline": "Diff splnT (3.5)",
    "diff_x_spline": "Diff X splnT (3.6)",
    "ctrl_cov": "OLS C (4.1)",
    "ctrl_cov_t": "OLS C T (4.2)",
    "ctrl_cov_spline": "OLS C splnT (4.3)",
    "its": "OLS (5.1)",
    "its_t": "OLS T (5.2)",
    "its_spline": "OLS splnT (5.3)",
}


def estimate(data: SeriesData, method: str, options: Options | None = None) -> Estimate:
    """Estimate the level change with one formulation."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    return METHODS[method](data, options or Options())


def estimate_all(
    data: SeriesData, options: Options | None = None, methods: list[str] | None = None, failures: dict | None = None
) -> list[Estimate]:
    """Estimate with every applicable formulation (a triangulation table).

    A formulation that cannot be fitted (e.g. a rank-deficient design) is
    skipped; pass a dict as ``failures`` to receive {method: reason}.
    """
    o = options or Options()
    names = methods or [m for m in METHODS if data.has_x or m not in NEEDS_X]
    out = []
    for m in names:
        try:
            out.append(METHODS[m](data, o))
        except (ValueError, np.linalg.LinAlgError) as exc:
            if failures is not None:
                failures[m] = str(exc)
    if not out:
        raise ValueError("no formulation could be fitted: " + "; ".join(f"{k}: {v}" for k, v in (failures or {}).items()))
    return out


def pretrend_test(data: SeriesData) -> dict:
    """Test for non-parallel pre-interruption trends (paper section 2.4).

    Regresses the pre-interruption difference (intervention minus control)
    on time; returns the slope, its standard error and two-sided p-value.
    """
    pre = data.post == 0
    if pre.sum() < 4:
        raise ValueError("need at least 4 pre-interruption points")
    yd = (data.y1 - data.y0)[pre]
    t = data.tindex[pre]
    X = np.column_stack([np.ones(t.size), t - t.mean()])
    fit = ols(yd, X)
    tstat = fit.beta[1] / fit.se[1]
    p = float(2 * stats.t.sf(abs(tstat), fit.df_resid))
    step = float(data.time[1] - data.time[0])
    return {
        "slope": float(fit.beta[1]),
        "se": float(fit.se[1]),
        "p": p,
        "n_pre": int(pre.sum()),
        "slope_unit": "per time step",
        "time_step": step,
        "se_type": "classical OLS",
    }
