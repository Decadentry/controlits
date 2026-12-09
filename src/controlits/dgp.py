"""Data-generating process for one intervention and one control series.

Follows equation 1 of Manca, Mackay and Lewsey (2026), a revision of
O'Neill et al. (2016):

    Y_it = X_it b1 + Post b2 + tau (D x Post) + lambda_t mu_i + e_it

with a level change only, the interruption at the midpoint, tau = 2 and the
error scenarios of the paper's Table 1 (homoscedastic SD 0.1; heteroscedastic
SD sqrt(|mean|) in one series and half of that in the other; AR(1) errors with
rho = 0.7). The paper's appendix with the exact parametrisation of X, mu and
lambda_t was not available to us, so those values are our own choices and
are listed in :class:`Scenario` (defaults below). Two of them were
calibrated to numbers reported in the paper: ``x_sd`` (SD of the observed
covariate) and ``lambda_slope`` (divergence of the unparallel trends) were set
so that the pre-trend test rejects in about 80% of homoscedastic unparallel
datasets with 24 points and about 65% of heteroscedastic ones with 312
points (paper section 3.3; experiments/calibrate_dgp.py). Two scenarios are
extensions: ``trend="irregular"`` (a smooth non-linear trend affecting
only the control series, cf. the paper's Appendix A9, shape chosen by us)
and ``outcome="poisson"`` (count outcomes, a limitation named in the paper).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .models import SeriesData

VARIANCES = ("homo", "het_int", "het_ctl")
TRENDS = ("parallel", "unparallel", "irregular")


@dataclass(frozen=True)
class Scenario:
    variance: str = "homo"  # homo | het_int (intervention series noisier) | het_ctl
    trend: str = "parallel"  # parallel | unparallel (linear divergence) | irregular
    rho: float = 0.0  # AR(1) coefficient of the errors
    outcome: str = "gaussian"  # gaussian | poisson (extension)
    tau: float = 2.0
    beta_x: float = 1.0
    beta_post: float = 1.0  # common post-interruption confounder
    mu_int: float = 7.0  # unobserved group effect, intervention (higher level)
    mu_ctl: float = 5.0
    x_mean_int: float = 0.5
    x_mean_ctl: float = 0.0
    x_sd: float = 0.55  # calibrated, see module docstring
    lambda_slope: float = 2.5  # calibrated; unparallel: lambda_t = 1 + lambda_slope * t / n
    irregular_amp: float = 1.0  # irregular: amplitude of the control-only trend
    irregular_freq: float = 3.0  # irregular: amp * sin(freq * pi * t / n); 3.0 = pre-specified shape
    homo_sd: float = 0.1

    def __post_init__(self) -> None:
        if self.variance not in VARIANCES:
            raise ValueError(f"variance must be one of {VARIANCES}")
        if self.trend not in TRENDS:
            raise ValueError(f"trend must be one of {TRENDS}")
        if not -1 < self.rho < 1:
            raise ValueError("rho must be in (-1, 1)")
        if self.outcome not in ("gaussian", "poisson"):
            raise ValueError("outcome must be 'gaussian' or 'poisson'")

    @property
    def label(self) -> str:
        parts = [self.variance, self.trend, f"rho{self.rho:g}"]
        if self.outcome != "gaussian":
            parts.append(self.outcome)
        if self.trend == "irregular" and self.irregular_freq != 3.0:
            parts.append(f"freq{self.irregular_freq:g}")
        return "/".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def irregular_trend(u: np.ndarray, amp: float = 1.0, freq: float = 3.0) -> np.ndarray:
    """Smooth non-linear trend on u in [0, 1] that rises and falls: amp * sin(freq pi u).

    freq = 3 was chosen before running the experiments; it is smooth at the
    interruption (u = 0.5) but its pre- and post-interruption means are equal,
    so a level-only DiD is unbiased under it. freq = 2.5 (unequal means) was
    added afterwards as a sensitivity analysis. A trend that changes sharply
    exactly at the interruption cannot be separated from a level change by any
    of the formulations.
    """
    return amp * np.sin(freq * np.pi * np.asarray(u, dtype=float))


def _ar1(innov: np.ndarray, rho: float) -> np.ndarray:
    if rho == 0:
        return innov
    e = np.empty_like(innov)
    e[0] = innov[0] / np.sqrt(1.0 - rho**2)  # stationary start
    for t in range(1, innov.size):
        e[t] = rho * e[t - 1] + innov[t]
    return e


def generate(n: int, sc: Scenario, rng: np.random.Generator) -> tuple[SeriesData, dict]:
    """Simulate one dataset with ``n`` time points per series.

    Returns the :class:`SeriesData` and the noise-free means (for checks).
    """
    if n < 8:
        raise ValueError("n must be >= 8")
    t = np.arange(n, dtype=float)
    post = (t >= n // 2).astype(float)
    u = t / n
    lam = 1.0 + sc.lambda_slope * u if sc.trend == "unparallel" else np.ones(n)
    x1 = rng.normal(sc.x_mean_int, sc.x_sd, n)
    x0 = rng.normal(sc.x_mean_ctl, sc.x_sd, n)
    m1 = x1 * sc.beta_x + post * sc.beta_post + sc.tau * post + lam * sc.mu_int
    m0 = x0 * sc.beta_x + post * sc.beta_post + lam * sc.mu_ctl
    if sc.trend == "irregular":
        m0 = m0 + irregular_trend(u, sc.irregular_amp, sc.irregular_freq)
    if sc.outcome == "poisson":
        y1 = rng.poisson(np.clip(m1, 0.1, None)).astype(float)
        y0 = rng.poisson(np.clip(m0, 0.1, None)).astype(float)
        if sc.rho != 0:
            raise ValueError("AR(1) errors are not defined for the Poisson outcome")
    else:
        if sc.variance == "homo":
            s1 = np.full(n, sc.homo_sd)
            s0 = np.full(n, sc.homo_sd)
        else:
            s1 = np.sqrt(np.abs(m1))
            s0 = np.sqrt(np.abs(m0))
            if sc.variance == "het_int":
                s0 = 0.5 * s0
            else:
                s1 = 0.5 * s1
        e1 = _ar1(rng.normal(0.0, 1.0, n) * s1, sc.rho)
        e0 = _ar1(rng.normal(0.0, 1.0, n) * s0, sc.rho)
        y1 = m1 + e1
        y0 = m0 + e0
    return SeriesData(y1=y1, y0=y0, post=post, x1=x1, x0=x0, time=t), {"m1": m1, "m0": m0}


def paper_grid(include_ar: bool = True) -> list[Scenario]:
    """The paper's 12 scenario combinations (3 variance x 2 trend x 2 rho)."""
    rhos = (0.0, 0.7) if include_ar else (0.0,)
    return [Scenario(variance=v, trend=tr, rho=r) for r in rhos for tr in ("parallel", "unparallel") for v in VARIANCES]


PAPER_NS = (24, 32, 40, 48, 56, 72, 88, 120, 184, 312)
