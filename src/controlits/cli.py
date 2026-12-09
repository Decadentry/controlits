"""Command-line interface: ``controlits analyse | simulate | demo``."""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from . import __version__
from .dgp import VARIANCES, Scenario, generate
from .models import METHODS, PAPER_LABELS, Options, SeriesData, estimate_all, pretrend_test
from .simulate import run_cell


def _read_csv(path: str) -> dict[str, list[str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return {k: [r[k] for r in rows] for k in rows[0]}


def _col(table: dict, name: str | None) -> np.ndarray | None:
    if name is None:
        return None
    if name not in table:
        raise ValueError(f"column {name!r} not found; columns are {list(table)}")
    try:
        return np.array([float(v) for v in table[name]])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"column {name!r} must be numeric with no missing values") from exc


def data_from_csv(path, time, treated, control, interruption, x_treated=None, x_control=None) -> SeriesData:
    table = _read_csv(path)
    t = _col(table, time)
    if t.size < 8:
        raise ValueError("need at least 8 time points")
    order = np.argsort(t, kind="stable")
    t = t[order]
    if np.unique(t).size != t.size:
        raise ValueError("time values must be unique (one row per time point)")
    steps = np.diff(t)
    if not np.allclose(steps, steps[0]):
        raise ValueError("time points must be equally spaced")
    y1 = _col(table, treated)[order]
    y0 = _col(table, control)[order]
    x1 = _col(table, x_treated)
    x0 = _col(table, x_control)
    if x1 is not None:
        x1 = x1[order]
    if x0 is not None:
        x0 = x0[order]
    post = (t >= interruption).astype(float)
    return SeriesData(y1=y1, y0=y0, post=post, x1=x1, x0=x0, time=t)


def _table(data: SeriesData, opts: Options, failures: dict | None = None) -> list[dict]:
    rows = []
    for e in estimate_all(data, opts, failures=failures):
        lo, hi = e.ci()
        rows.append(
            {
                "method": e.method,
                "label": PAPER_LABELS[e.method],
                "family": e.family,
                "tau": e.tau,
                "se": e.se,
                "ci_low": lo,
                "ci_high": hi,
                "p": e.pvalue(),
                **({"knots": e.extra["knots"]} if "knots" in e.extra else {}),
            }
        )
    return rows


def _print_table(rows: list[dict], pre: dict, failures: dict | None = None) -> None:
    print(f"{'formulation':28s} {'tau':>9s} {'SE':>8s} {'95% CI':>21s}")
    for r in rows:
        print(f"{r['label']:28s} {r['tau']:9.3f} {r['se']:8.3f} [{r['ci_low']:8.3f}, {r['ci_high']:8.3f}]")
        if not r["se"] > 0:
            print("    warning: standard error is 0 (degenerate fit); do not interpret this row")
    for m, why in (failures or {}).items():
        print(f"{PAPER_LABELS[m]:28s} not fitted: {why}")
    print(
        f"\npre-interruption trend in (treated - control): slope {pre['slope']:.4f} per step, p = {pre['p']:.3g} "
        f"(n_pre = {pre['n_pre']}; a large p does NOT prove parallel trends)"
    )
    print("Research and education use only.")


def _opts(a) -> Options:
    return Options(robust=a.robust, ar1_single=a.ar1_single, diff_hac=a.diff_hac, knots=a.knots, knot_placement=a.knot_placement)


def cmd_analyse(a) -> int:
    data = data_from_csv(a.csv, a.time, a.treated, a.control, a.interruption, a.x_treated, a.x_control)
    failures: dict = {}
    rows = _table(data, _opts(a), failures)
    pre = pretrend_test(data)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            payload = {"estimates": rows, "not_fitted": failures, "pretrend": pre, "n": data.n, "options": _opts(a).__dict__}
            json.dump(payload, fh, indent=2)
    _print_table(rows, pre, failures)
    return 0


def cmd_demo(a) -> int:
    sc = Scenario(variance=a.variance, trend=a.trend, rho=a.rho)
    data, _ = generate(a.n, sc, np.random.default_rng(a.seed))
    print(f"Simulated scenario {sc.label}, n = {a.n} per series, true level change tau = {sc.tau}\n")
    _print_table(_table(data, _opts(a)), pretrend_test(data))
    return 0


def cmd_simulate(a) -> int:
    sc = Scenario(variance=a.variance, trend=a.trend, rho=a.rho, outcome=a.outcome)
    methods = a.methods or list(METHODS)
    overrides = {"diff_hac": a.diff_hac, "knot_placement": a.knot_placement}
    if a.knots:
        overrides["knots"] = a.knots
    cells = [run_cell(sc, n, a.reps, a.seed + i, methods=methods, option_overrides=overrides) for i, n in enumerate(a.n)]
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(cells, fh, indent=2)
    for c in cells:
        print(f"\n{c['label']}  n={c['n']}  reps={c['reps']}  pre-trend test rejects {c['pretrend_reject_rate']:.1%}")
        print(f"  {'formulation':28s} {'bias':>8s} {'(MCSE)':>8s} {'SE ratio':>8s} {'coverage':>8s} {'failed':>6s}")
        for m, r in c["methods"].items():
            print(
                f"  {PAPER_LABELS[m]:28s} {r['bias']:8.3f} ({r['mcse_bias']:6.3f}) "
                f"{r['se_ratio']:8.2f} {r['coverage']:8.1%} {r['failed']:6d}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="controlits", description="Controlled interrupted time series: compare ways to include a control series."
    )
    p.add_argument("--version", action="version", version=f"controlits {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_opts(sp):
        sp.add_argument("--robust", action="store_true", help="White (HC1) SEs for formulations without an error model")
        sp.add_argument("--ar1-single", action="store_true", help="AR(1) FGLS for single-series formulations")
        sp.add_argument("--diff-hac", action="store_true", help="Newey-West SEs for the ITS of the difference")
        sp.add_argument("--knots", type=int, choices=[3, 4, 5, 6, 7], help="fix the spline knot number (default: 3-5 by AIC)")
        sp.add_argument("--knot-placement", choices=["harrell", "interruption"], default="harrell")

    a = sub.add_parser("analyse", help="analyse a CSV with one row per time point")
    a.add_argument("csv")
    a.add_argument("--time", required=True, help="numeric, equally spaced time column (e.g. week number)")
    a.add_argument("--treated", required=True, help="intervention-series column")
    a.add_argument("--control", required=True, help="control-series column")
    a.add_argument("--interruption", type=float, required=True, help="first post-interruption time value")
    a.add_argument("--x-treated")
    a.add_argument("--x-control")
    a.add_argument("--json", help="write results to this JSON file")
    add_opts(a)
    a.set_defaults(func=cmd_analyse)

    def add_scen(sp):
        sp.add_argument("--variance", choices=VARIANCES, default="homo")
        sp.add_argument("--trend", choices=["parallel", "unparallel", "irregular"], default="parallel")
        sp.add_argument("--rho", type=float, default=0.0)

    d = sub.add_parser("demo", help="simulate one dataset and analyse it")
    add_scen(d)
    d.add_argument("--n", type=int, default=72)
    d.add_argument("--seed", type=int, default=1)
    add_opts(d)
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("simulate", help="Monte Carlo performance of the formulations")
    add_scen(s)
    s.add_argument("--outcome", choices=["gaussian", "poisson"], default="gaussian")
    s.add_argument("--n", type=int, nargs="+", default=[24, 72])
    s.add_argument("--reps", type=int, default=300)
    s.add_argument("--seed", type=int, default=20261209)
    s.add_argument("--methods", nargs="+", choices=sorted(METHODS))
    s.add_argument("--diff-hac", action="store_true")
    s.add_argument("--knots", type=int, choices=[3, 4, 5, 6, 7])
    s.add_argument("--knot-placement", choices=["harrell", "interruption"], default="harrell")
    s.add_argument("--out", help="write JSON results here")
    s.set_defaults(func=cmd_simulate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        if getattr(a, "reps", 2) < 2:
            raise ValueError("--reps must be >= 2")
        if hasattr(a, "n") and isinstance(a.n, list) and any(n < 8 for n in a.n):
            raise ValueError("--n values must be >= 8")
        if isinstance(getattr(a, "n", None), int) and a.n < 8:
            raise ValueError("--n must be >= 8")
        return a.func(a)
    except (ValueError, OSError) as exc:
        print(f"controlits: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
