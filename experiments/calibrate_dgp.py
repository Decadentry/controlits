"""Calibrate the two DGP parameters not reported in the paper's main text.

Targets (Manca et al. 2026, section 3.3): the pre-interruption parallel-trend
test rejects in ~80% of homoscedastic unparallel datasets with 24 points and
in 65-68% of heteroscedastic unparallel datasets with 312 points.
Writes results/calibration.json.
"""

import json
from pathlib import Path

import numpy as np

from controlits.dgp import Scenario, generate
from controlits.models import pretrend_test

OUT = Path(__file__).resolve().parents[1] / "results" / "calibration.json"


def rate(variance, n, x_sd, slope, reps=2000, seed=12):
    rng = np.random.default_rng(seed)
    sc = Scenario(variance=variance, trend="unparallel", x_sd=x_sd, lambda_slope=slope)
    return float(np.mean([pretrend_test(generate(n, sc, rng)[0])["p"] < 0.05 for _ in range(reps)]))


def main():
    grid = []
    for slope in (2.0, 2.5, 3.0):
        for x_sd in (0.4, 0.55, 0.7):
            grid.append(
                {
                    "lambda_slope": slope,
                    "x_sd": x_sd,
                    "homo_24": rate("homo", 24, x_sd, slope),
                    "het_int_312": rate("het_int", 312, x_sd, slope, reps=1000),
                }
            )
    chosen = {"lambda_slope": 2.5, "x_sd": 0.55}
    checks = {
        f"{v}_{n}": rate(v, n, chosen["x_sd"], chosen["lambda_slope"], seed=99)
        for v in ("homo", "het_int", "het_ctl")
        for n in (24, 312)
    }
    out = {
        "targets": {"homo_24": 0.80, "het_312": "0.65-0.68", "homo_312": 0.95, "het_24": "0.24-0.25"},
        "grid": grid,
        "chosen": chosen,
        "checks_seed99_2000reps": checks,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
