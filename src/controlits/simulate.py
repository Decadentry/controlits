"""Monte Carlo comparison of the formulations across scenarios and lengths."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .dgp import Scenario, generate
from .models import METHODS, Options, pretrend_test
from .performance import performance


def options_for(sc: Scenario, **overrides) -> Options:
    """The paper's error-handling rule: White SEs when heteroscedastic, AR(1) for single series when autocorrelated."""
    kw = {"robust": sc.variance != "homo" or sc.outcome == "poisson", "ar1_single": sc.rho != 0}
    kw.update(overrides)
    return Options(**kw)


def run_cell(
    sc: Scenario, n: int, reps: int, seed: int, methods: list[str] | None = None, option_overrides: dict | None = None
) -> dict:
    """Simulate ``reps`` datasets of length ``n`` and summarise each method."""
    if reps < 2:
        raise ValueError("reps must be >= 2")
    methods = methods or list(METHODS)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    opts = options_for(sc, **(option_overrides or {}))
    rng = np.random.default_rng(seed)
    est = {m: np.full((reps, 4), np.nan) for m in methods}
    knots = {m: [] for m in methods}
    pre_p = np.full(reps, np.nan)
    for r in range(reps):
        data, _ = generate(n, sc, rng)
        pre_p[r] = pretrend_test(data)["p"]
        for m in methods:
            try:
                e = METHODS[m](data, opts)
            except (ValueError, np.linalg.LinAlgError):
                continue
            lo, hi = e.ci()
            est[m][r] = (e.tau, e.se, lo, hi)
            if "knots" in e.extra:
                knots[m].append(e.extra["knots"])
    out = {
        "scenario": sc.to_dict(),
        "label": sc.label,
        "n": n,
        "reps": reps,
        "seed": seed,
        "options": opts.__dict__,
        "methods": {},
    }
    for m in methods:
        a = est[m]
        res = performance(a[:, 0], a[:, 1], a[:, 2], a[:, 3], sc.tau)
        if knots[m]:
            res["knots_mean"] = float(np.mean(knots[m]))
        out["methods"][m] = res
    out["pretrend_reject_rate"] = float(np.mean(pre_p < 0.05))
    out["pretrend_mcse"] = float(np.sqrt(out["pretrend_reject_rate"] * (1 - out["pretrend_reject_rate"]) / reps))
    return out


def _cell_args(args):
    return run_cell(*args)


def run_grid(
    scenarios: list[Scenario],
    ns: list[int],
    reps: int,
    base_seed: int = 20261209,
    workers: int = 1,
    methods=None,
    option_overrides=None,
) -> list[dict]:
    """Run every (scenario, n) cell; seeds are fixed per cell for reproducibility."""
    jobs = []
    for i, sc in enumerate(scenarios):
        for j, n in enumerate(ns):
            jobs.append((sc, int(n), reps, base_seed + 1000 * i + j, methods, option_overrides))
    if workers <= 1:
        return [run_cell(*a) for a in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_cell_args, jobs))
