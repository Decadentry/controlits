"""Main simulation study (CPU, about 1 hour on 2 cores).

Usage: python experiments/run_simulation.py [part ...] [--reps R] [--workers W]
Parts: grid irregular knots nw poisson (default: all). Writes results/*.json.

grid      the paper's 12 scenarios x 10 series lengths x 21 formulations
irregular irregular control-only trend (paper Appendix A9 analogue), 3 variance settings
irregular2 post-hoc sensitivity: the same with sin(2.5 pi u) (unequal pre/post means)
knots     extension: spline knots at Harrell percentiles vs one knot at the interruption,
          including a null effect (tau = 0) to check false-positive rates
nw        extension: Newey-West SEs for the ITS of the difference under AR(1) errors
poisson   extension: count outcomes (Poisson) with the same mean structure
fixedknots extension: spline formulations with a fixed knot number (3 or 5) instead of choosing
          3-5 knots by AIC in each dataset (post-selection effect on standard errors)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from controlits.dgp import PAPER_NS, VARIANCES, Scenario, paper_grid
from controlits.simulate import run_grid

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPLINE_METHODS = ["cits_fe_spline", "did_fe_spline", "diff_spline", "diff_x_spline"]
DIFF_X = ["diff_x", "diff_x_t", "diff_x_spline"]


def save(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", default=["grid", "irregular", "irregular2", "knots", "nw", "poisson", "fixedknots"])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ns = list(PAPER_NS)
    t0 = time.time()
    meta = {"reps": a.reps, "ns": ns}
    if "grid" in a.parts:
        cells = run_grid(paper_grid(), ns, a.reps, base_seed=1, workers=a.workers)
        save("paper_grid.json", {"meta": meta, "cells": cells})
        print(f"grid done {time.time() - t0:.0f}s", flush=True)
    if "irregular" in a.parts:
        scs = [Scenario(variance=v, trend="irregular") for v in VARIANCES]
        cells = run_grid(scs, ns, a.reps, base_seed=100001, workers=a.workers)
        save("irregular.json", {"meta": meta, "cells": cells})
        print(f"irregular done {time.time() - t0:.0f}s", flush=True)
    if "irregular2" in a.parts:
        scs = [Scenario(variance=v, trend="irregular", irregular_freq=2.5) for v in VARIANCES]
        cells = run_grid(scs, ns, a.reps, base_seed=110001, workers=a.workers)
        save("irregular_freq2p5.json", {"meta": meta, "cells": cells})
        print(f"irregular2 done {time.time() - t0:.0f}s", flush=True)
    if "knots" in a.parts:
        kns = [24, 48, 72, 120, 312]
        out = {}
        for tau in (2.0, 0.0):
            scs = [
                Scenario(variance=v, trend=tr, tau=tau)
                for tr in ("parallel", "unparallel", "irregular")
                for v in ("homo", "het_int")
            ]
            for place in ("harrell", "interruption"):
                out[f"tau{tau:g}_{place}"] = run_grid(
                    scs,
                    kns,
                    a.reps,
                    base_seed=200001 + int(tau),
                    workers=a.workers,
                    methods=SPLINE_METHODS,
                    option_overrides={"knot_placement": place},
                )
        save("ext_knots.json", {"meta": {**meta, "ns": kns}, "runs": out})
        print(f"knots done {time.time() - t0:.0f}s", flush=True)
    if "nw" in a.parts:
        scs = [replace(s) for s in paper_grid() if s.rho != 0]
        out = {}
        for hac in (False, True):
            out["nw" if hac else "default"] = run_grid(
                scs, ns, a.reps, base_seed=300001, workers=a.workers, methods=DIFF_X, option_overrides={"diff_hac": hac}
            )
        save("ext_newey_west.json", {"meta": meta, "runs": out})
        print(f"nw done {time.time() - t0:.0f}s", flush=True)
    if "poisson" in a.parts:
        scs = [Scenario(outcome="poisson", trend=tr) for tr in ("parallel", "unparallel")]
        cells = run_grid(scs, ns, a.reps, base_seed=400001, workers=a.workers)
        save("ext_poisson.json", {"meta": meta, "cells": cells})
        print(f"poisson done {time.time() - t0:.0f}s", flush=True)
    if "fixedknots" in a.parts:
        scs = [s for s in paper_grid() if s.rho == 0] + [Scenario(variance=v, trend="irregular") for v in ("homo", "het_int")]
        out = {}
        for k in (3, 5):
            out[f"knots{k}"] = run_grid(
                scs, ns, a.reps, base_seed=1, workers=a.workers, methods=SPLINE_METHODS, option_overrides={"knots": k}
            )
        save("ext_fixed_knots.json", {"meta": meta, "runs": out})
        print(f"fixedknots done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
