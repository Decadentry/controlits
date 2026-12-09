"""Simulation performance measures with Monte Carlo standard errors.

Definitions follow Morris, White and Crowther (Stat Med 2019;38:2074-2102):
bias, empirical SE, model-based SE (root mean of the squared SEs), the
ratio model SE / empirical SE, and coverage of nominal 95% intervals, each
with its Monte Carlo standard error (MCSE).
"""

from __future__ import annotations

import numpy as np


def performance(tau_hat: np.ndarray, se: np.ndarray, lo: np.ndarray, hi: np.ndarray, truth: float) -> dict:
    tau_hat = np.asarray(tau_hat, dtype=float)
    se = np.asarray(se, dtype=float)
    ok = np.isfinite(tau_hat) & np.isfinite(se)
    r = int(ok.sum())
    if r < 2:
        raise ValueError("need at least 2 successful repetitions")
    th, s, lo, hi = tau_hat[ok], se[ok], np.asarray(lo)[ok], np.asarray(hi)[ok]
    bias = float(th.mean() - truth)
    emp = float(th.std(ddof=1))
    mod = float(np.sqrt(np.mean(s**2)))
    cover = float(np.mean((lo <= truth) & (truth <= hi)))
    mcse_bias = emp / np.sqrt(r)
    mcse_emp = emp / np.sqrt(2 * (r - 1))
    mcse_mod = float(np.sqrt(np.var(s**2, ddof=1) / (4 * r * mod**2))) if mod > 0 else float("nan")
    ratio = mod / emp if emp > 0 else float("nan")
    mcse_ratio = ratio * np.sqrt((mcse_mod / mod) ** 2 + (mcse_emp / emp) ** 2) if emp > 0 and mod > 0 else float("nan")
    return {
        "reps": r,
        "failed": int((~ok).sum()),
        "bias": bias,
        "abs_bias": abs(bias),
        "rel_bias_pct": 100.0 * bias / truth if truth else float("nan"),
        "mcse_bias": float(mcse_bias),
        "emp_se": emp,
        "mcse_emp_se": float(mcse_emp),
        "mod_se": mod,
        "se_ratio": float(ratio),
        "mcse_se_ratio": float(mcse_ratio),
        "coverage": cover,
        "mcse_coverage": float(np.sqrt(cover * (1 - cover) / r)),
        "rmse": float(np.sqrt(np.mean((th - truth) ** 2))),
    }
