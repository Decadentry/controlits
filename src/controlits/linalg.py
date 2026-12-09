"""Lean least-squares fits with several standard-error options.

The simulation study fits millions of small regressions, so this module
implements ordinary least squares directly with NumPy. Standard errors:

* ``classical``: homoscedastic OLS variance.
* ``hc1``: White heteroscedasticity-consistent variance with the n/(n-k)
  small-sample factor (Stata ``vce(robust)``).
* ``nw``: Newey-West HAC variance for a single time series (Bartlett kernel).
* ``dk``: Driscoll-Kraay variance for panels: scores are summed over panels
  within each time point and a Newey-West estimator is applied to the
  resulting time series (Driscoll and Kraay 1998; Hoechle 2007), with the
  n/(n-k) small-sample factor.

All options are cross-checked against statsmodels in the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COV_TYPES = ("classical", "hc1", "nw", "dk")


@dataclass(frozen=True)
class Fit:
    """Result of a least-squares fit."""

    beta: np.ndarray
    cov: np.ndarray
    resid: np.ndarray
    df_resid: int
    nobs: int
    rss: float
    cov_type: str

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    def aic(self) -> float:
        """Gaussian log-likelihood AIC (same convention as statsmodels OLS)."""
        n = self.nobs
        k = self.beta.size
        llf = -n / 2.0 * (np.log(2 * np.pi) + np.log(self.rss / n) + 1.0)
        return float(-2.0 * llf + 2.0 * k)


def default_maxlags(nobs_time: int) -> int:
    """Rule-of-thumb lag length floor(4 (T/100)^(2/9)) (Newey and West 1994)."""
    return int(np.floor(4.0 * (nobs_time / 100.0) ** (2.0 / 9.0)))


def _bartlett_hac(scores_t: np.ndarray, maxlags: int) -> np.ndarray:
    """Bartlett-kernel long-run covariance of a (T x k) score series."""
    s = scores_t
    omega = s.T @ s
    for lag in range(1, maxlags + 1):
        w = 1.0 - lag / (maxlags + 1.0)
        gamma = s[lag:].T @ s[:-lag]
        omega += w * (gamma + gamma.T)
    return omega


def ols(
    y: np.ndarray,
    X: np.ndarray,
    cov_type: str = "classical",
    time: np.ndarray | None = None,
    maxlags: int | None = None,
) -> Fit:
    """Fit ``y = X beta + e`` by least squares.

    Parameters
    ----------
    y, X
        Outcome vector (n,) and design matrix (n, k) of full column rank.
    cov_type
        One of :data:`COV_TYPES`.
    time
        Integer time index (n,), required for ``dk`` (rows sharing a time value
        are summed) and used to order rows for ``nw``.
    maxlags
        Lag truncation for ``nw``/``dk``; default :func:`default_maxlags`.
    """
    if cov_type not in COV_TYPES:
        raise ValueError(f"cov_type must be one of {COV_TYPES}, got {cov_type!r}")
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be (n, k) and y must be (n,) with matching n")
    n, k = X.shape
    if n <= k:
        raise ValueError(f"need more observations than parameters (n={n}, k={k})")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise ValueError("y and X must be finite")
    if np.linalg.matrix_rank(X) < k:
        raise ValueError("design matrix is rank deficient")
    # QR solve: avoids squaring the condition number of X
    q, r = np.linalg.qr(X)
    beta = np.linalg.solve(r, q.T @ y)
    r_inv = np.linalg.inv(r)
    xtx_inv = r_inv @ r_inv.T
    resid = y - X @ beta
    rss = float(resid @ resid)
    df_resid = n - k
    if cov_type == "classical":
        cov = xtx_inv * (rss / df_resid)
    elif cov_type == "hc1":
        meat = (X * resid[:, None] ** 2).T @ X
        cov = xtx_inv @ meat @ xtx_inv * (n / df_resid)
    else:
        if time is None:
            if cov_type == "dk":
                raise ValueError("cov_type='dk' needs the time index")
            time = np.arange(n)
        time = np.asarray(time)
        uniq, inv = np.unique(time, return_inverse=True)
        scores = X * resid[:, None]
        if cov_type == "nw" and uniq.size != n:
            raise ValueError("cov_type='nw' is for a single series (one row per time point); use 'dk' for panels")
        st = np.zeros((uniq.size, k))
        np.add.at(st, inv, scores)
        lags = default_maxlags(uniq.size) if maxlags is None else int(maxlags)
        if lags < 0:
            raise ValueError("maxlags must be >= 0")
        omega = _bartlett_hac(st, lags)
        cov = xtx_inv @ omega @ xtx_inv
        if cov_type == "dk":
            # small-sample factor n/(n-k), as statsmodels 'hac-groupsum' with use_correction='hac'
            cov *= n / df_resid
    return Fit(beta=beta, cov=cov, resid=resid, df_resid=df_resid, nobs=n, rss=rss, cov_type=cov_type)
