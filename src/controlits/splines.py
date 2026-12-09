"""Restricted cubic splines of time (Harrell 2015, Stata ``mkspline, cubic``)."""

from __future__ import annotations

import numpy as np

# Harrell's default knot percentiles (Regression Modeling Strategies, Table 2.3;
# the same defaults as Stata's mkspline ... cubic).
HARRELL_PERCENTILES: dict[int, tuple[float, ...]] = {
    3: (10.0, 50.0, 90.0),
    4: (5.0, 35.0, 65.0, 95.0),
    5: (5.0, 27.5, 50.0, 72.5, 95.0),
    6: (5.0, 23.0, 41.0, 59.0, 77.0, 95.0),
    7: (2.5, 18.33, 34.17, 50.0, 65.83, 81.67, 97.5),
}


def harrell_knots(x: np.ndarray, nknots: int) -> np.ndarray:
    """Knots at Harrell's default percentiles of ``x`` (3 to 7 knots)."""
    if nknots not in HARRELL_PERCENTILES:
        raise ValueError(f"nknots must be in {sorted(HARRELL_PERCENTILES)}, got {nknots}")
    x = np.asarray(x, dtype=float)
    knots = np.percentile(x, HARRELL_PERCENTILES[nknots])
    if np.unique(knots).size < nknots:
        raise ValueError("knots are not distinct; too few unique values of x")
    return knots


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted cubic spline basis without the intercept.

    Returns an (n, K-1) matrix: the first column is ``x`` itself and the
    remaining K-2 columns are the non-linear terms, scaled by
    ``(t_K - t_1)^2`` as in Stata's ``mkspline``. The fitted function is
    linear beyond the outer knots.
    """
    x = np.asarray(x, dtype=float)
    t = np.sort(np.asarray(knots, dtype=float))
    k = t.size
    if k < 3:
        raise ValueError("need at least 3 knots")

    def pos3(z: np.ndarray) -> np.ndarray:
        return np.clip(z, 0.0, None) ** 3

    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    for j in range(k - 2):
        term = (
            pos3(x - t[j])
            - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
            + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])
        )
        cols.append(term / scale)
    return np.column_stack(cols)
