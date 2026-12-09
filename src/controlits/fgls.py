"""Feasible GLS for AR(1) errors (single series and panels).

* :func:`ar1_fgls` - iterated Prais-Winsten regression for one series with
  AR(1) errors. It is used for the single-series formulations (uncontrolled
  ITS, control-as-covariate) in the autocorrelated scenarios. The source
  paper fitted ARMA models in Stata; Prais-Winsten FGLS targets the same
  AR(1) error model and is much faster (difference disclosed in the README).
* :func:`panel_fgls` - two-step panel FGLS with panel-specific AR(1)
  coefficients and panel-specific variances, in the spirit of Stata
  ``xtgls, panels(heteroskedastic) corr(psar1)``. Cross-panel correlation is
  not modelled (with two panels it is barely identified).
"""

from __future__ import annotations

import numpy as np

from .linalg import Fit, ols


def _rho(resid: np.ndarray) -> float:
    r = np.asarray(resid, dtype=float)
    if r.size < 3:
        return 0.0
    den = float(r[:-1] @ r[:-1])
    if den <= 0:
        return 0.0
    rho = float(r[1:] @ r[:-1]) / den
    return float(np.clip(rho, -0.99, 0.99))


def _prais_winsten(v: np.ndarray, rho: float) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    out = np.empty_like(v)
    out[0] = np.sqrt(1.0 - rho**2) * v[0]
    out[1:] = v[1:] - rho * v[:-1]
    return out


def ar1_fgls(
    y: np.ndarray, X: np.ndarray, max_iter: int = 20, tol: float = 1e-6, cov_type: str = "classical"
) -> tuple[Fit, float]:
    """Iterated Prais-Winsten FGLS. Rows must be in time order.

    Returns the fit on the transformed data and the estimated AR(1) coefficient.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    fit = ols(y, X)
    rho = 0.0
    for _ in range(max_iter):
        resid = y - X @ fit.beta
        new_rho = _rho(resid)
        yt = _prais_winsten(y, new_rho)
        Xt = np.column_stack([_prais_winsten(X[:, j], new_rho) for j in range(X.shape[1])])
        fit = ols(yt, Xt, cov_type=cov_type)
        converged = abs(new_rho - rho) < tol
        rho = new_rho
        if converged:
            break
    return fit, rho


def panel_fgls(y: np.ndarray, X: np.ndarray, panel: np.ndarray, time: np.ndarray) -> tuple[Fit, dict]:
    """Two-step panel FGLS with panel-specific AR(1) and variances.

    Rows may be in any order; within each panel they are sorted by ``time``.
    The returned covariance is the GLS covariance (X*'X*)^-1 after both
    transformations (large-sample, normal-theory inference).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    panel = np.asarray(panel)
    time = np.asarray(time)
    first = ols(y, X)
    resid = y - X @ first.beta
    ys, Xs, info = [], [], {"rho": {}, "sigma": {}}
    for p in np.unique(panel):
        idx = np.where(panel == p)[0]
        idx = idx[np.argsort(time[idx], kind="stable")]
        rho = _rho(resid[idx])
        info["rho"][p.item() if hasattr(p, "item") else p] = rho
        yt = _prais_winsten(y[idx], rho)
        Xt = np.column_stack([_prais_winsten(X[idx, j], rho) for j in range(X.shape[1])])
        ys.append(yt)
        Xs.append(Xt)
    # step 2: panel variances from the AR-transformed OLS residuals
    yt_all = np.concatenate(ys)
    Xt_all = np.vstack(Xs)
    mid = ols(yt_all, Xt_all)
    e = yt_all - Xt_all @ mid.beta
    offsets = np.cumsum([0] + [len(v) for v in ys])
    w = np.empty_like(yt_all)
    for j, p in enumerate(np.unique(panel)):
        sl = slice(offsets[j], offsets[j + 1])
        s2 = float(e[sl] @ e[sl]) / (offsets[j + 1] - offsets[j])
        s2 = max(s2, 1e-12)
        info["sigma"][p.item() if hasattr(p, "item") else p] = float(np.sqrt(s2))
        w[sl] = 1.0 / np.sqrt(s2)
    yw = yt_all * w
    Xw = Xt_all * w[:, None]
    fit = ols(yw, Xw)
    xtx_inv = np.linalg.pinv(Xw.T @ Xw)
    gls = Fit(beta=fit.beta, cov=xtx_inv, resid=fit.resid, df_resid=fit.df_resid, nobs=fit.nobs, rss=fit.rss, cov_type="fgls")
    return gls, info
