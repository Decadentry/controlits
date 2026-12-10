# controlits

[![tests](https://github.com/Decadentry/controlits/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/controlits/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25073754.svg)](https://doi.org/10.5281/zenodo.25073754)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Controlled interrupted time series in Python: compare ways to include a control series (CITS, difference-in-differences,
ITS of the difference, splines), with a reproducible simulation study.**

> Research and education use only. This is statistical software for evaluating interventions with time-series data;
> it is not a medical device and gives no clinical or policy advice.

`controlits` is an open, independent Python implementation of the 21 segmented-regression formulations compared by
Manca, Mackay and Lewsey, *"Are We in Control? How Best to Include a Control Group in Interrupted Time Series Designs:
A Simulation Study"*, J Eval Clin Pract 2026;32(4):e70466, [doi:10.1111/jep.70466](https://doi.org/10.1111/jep.70466)
(open access). The authors ran their study in Stata 18; this package is written from the paper's text, shares no code
with it and is not endorsed by the authors.

It does two things:

1. **Analyse your data**: give it one intervention series and one control series (a CSV with one row per time point, numeric
   equally spaced time) and it fits every formulation, returns a *triangulation table* of level-change estimates with 95% CIs, and runs the
   pre-interruption parallel-trend check.
2. **Rerun and extend the simulation study**: the paper's 12 scenarios x 10 series lengths, 1,000 repetitions per cell
   (the paper used 300) with Monte Carlo standard errors, plus extensions named in the paper's limitations.

## Install and quick start

```bash
git clone https://github.com/Decadentry/controlits && cd controlits
pip install -e ".[dev]"          # numpy + scipy; statsmodels only for the cross-check tests
python -m pytest -q              # 24 tests
controlits demo --trend unparallel --n 48
controlits analyse my_series.csv --time week --treated y_area_a --control y_area_b --interruption 52 --robust
controlits simulate --variance het_int --trend unparallel --n 24 72 --reps 300
```

In Python:

```python
from controlits import SeriesData, Options, estimate_all, pretrend_test
d = SeriesData(y1=treated, y0=control, post=post)          # post = 0 before, 1 from the interruption on
for e in estimate_all(d, Options(robust=True)):
    print(e.method, e.tau, e.ci())
print(pretrend_test(d))
```

## The formulations (paper Table 2)

| family | names in `controlits` | what it assumes about the counterfactual |
|---|---|---|
| 1 CITS panel regression | `cits_fe_t`, `cits_dk_t` (Driscoll-Kraay SE), `cits_fe_spline`, `cits_fgls_t` | group-specific linear trends |
| 2 DiD panel regression | `did_fe`, `did_fe_t`, `did_dk_t`, `did_fe_spline`, `did_fgls_t` | common trend (parallel) |
| 3 ITS of the difference (treated - control) | `diff`, `diff_x`, `diff_t`, `diff_x_t`, `diff_spline`, `diff_x_spline` | constant, linear or spline difference |
| 4 control series as a covariate | `ctrl_cov`, `ctrl_cov_t`, `ctrl_cov_spline` | (paper: not recommended) |
| 5 uncontrolled ITS | `its`, `its_t`, `its_spline` | pre-period trend only |

Splines are restricted cubic splines of time with Harrell's knot percentiles; by default 3, 4 or 5 knots are chosen by
AIC in each dataset (paper: "based on information criteria"). Options follow the paper's rules: `robust=True` (White
SEs for formulations without their own error model, used in the heteroscedastic scenarios) and `ar1_single=True`
(AR(1) errors for single-series formulations, used in the autocorrelated scenarios). Extensions: `diff_hac=True`
(Newey-West SEs for the ITS of the difference), `knots=3..7` and `knot_placement="interruption"`.

All lightweight estimators are checked against statsmodels in the tests (OLS, HC1, Newey-West and Driscoll-Kraay SEs
agree to 1e-10).

## Simulation design and how it differs from the paper

The data-generating process is the paper's equation 1 (after O'Neill et al. 2016): level change tau = 2 at the
midpoint, a common post-interruption confounder, an observed covariate, and an unobserved group effect with a time
weight lambda_t (1 for parallel trends; increasing linearly for unparallel trends). Error scenarios as in the paper's
Table 1: homoscedastic SD 0.1; heteroscedastic SD sqrt(|mean|) in one series and half of that in the other; AR(1) with
rho = 0.7. The supplementary appendix with the paper's exact parametrisation could not be retrieved, so:

* two parameters were **calibrated** to rates reported in the paper: covariate SD 0.55 and trend divergence 2.5 make the
  pre-trend test reject in 81.6% of homoscedastic unparallel datasets with 24 points (paper: 80%) and, with 312 points,
  in 66.8% (noisier intervention series) and 74.9% (noisier control series) of heteroscedastic ones (paper: 65-68%);
  the same settings give 100% (paper: 95%) and 9.0-10.2% (paper: 24-25%) at the other two reported points
  ([results/calibration.json](results/calibration.json));
* all other values (group effects 7 and 5, covariate means, confounder size 1) are our own choices
  ([src/controlits/dgp.py](src/controlits/dgp.py)). The confounder size 1 was set so that it equals half of the effect,
  as the paper's reported uncontrolled-ITS bias implies; the DiD bias under unparallel trends (2.5) follows directly
  from the divergence parameter. These two "agreements" below are therefore built in, not findings;
* Table 1 of the paper can be read in two ways for the third heteroscedastic scenario ("control with higher level");
  we kept the intervention series at the higher mean level and only made the control series the noisier one. We
  used the SD (not variance) of 0.5 x sigma in the less noisy series, as in Table 1;
* panel FGLS models panel-specific AR(1) and variances but not cross-panel correlation, and the single-series AR(1)
  models use iterated Prais-Winsten FGLS rather than Stata's ARMA maximum likelihood. White SEs are plain HC1, not
  clustered by series (with two series, clustering is not usable). The error-model switches (White SEs, AR(1)) are
  set from the true scenario, as in the paper's rule.

Numerical agreement with the paper is therefore not expected; the comparison below is about direction and ranking.

## Results (1,000 repetitions per cell; all numbers from `results/`)

Full tables: [docs/results_tables.md](docs/results_tables.md). Numeric summary: [results/summary.json](results/summary.json).

![bias and coverage](docs/figures/bias_coverage_independent.png)

**Where we agree with the paper**

* With all assumptions met (homoscedastic, parallel, independent errors) every formulation that matches the design has
  negligible bias (largest |bias| 0.006 across CITS, DiD and ITS of the difference with covariates, n = 24-312;
  0.036 without covariates).
* The uncontrolled ITS and the control-as-covariate models are biased by about half the effect (0.997 to 1.004; paper:
  0.994 to 1.003) and this does not shrink with more data (built in by our choice of confounder size, see above).
* Under linearly diverging trends the panel DiD models with OLS are biased by 2.49-2.50 at every n (by construction)
  while CITS and the ITS of the difference with covariates and a time term stay unbiased (|bias| <= 0.003; without
  covariates up to 0.041).

**Where we differ**

* **Data-driven knot selection costs coverage.** With 3-5 knots chosen by AIC in each dataset, the ITS of the
  difference with splines and covariates (`diff_x_spline`) covered 91.0-93.2% in the homoscedastic parallel scenario
  (`diff_spline` 91.1-93.8%) and as low as 86% in small heteroscedastic samples (SE ratio about 0.8). With 3 fixed
  knots on the same simulated datasets, `diff_x_spline` covered 94.1-95.4% in that scenario. The CITS spline model was
  unaffected (the spline there is shared by both series). Part of the small-sample shortfall is not selection: with 5
  fixed knots and heteroscedastic noise, coverage at n = 24 was still 87.7-89.7% (3 knots: 91.7-94.2%), which points to
  small-sample bias of HC1 SEs as parameters are added. The paper reports coverage above 94% for these models.
* **Autocorrelated errors (rho = 0.7).** The paper reports that the ITS of the difference with time covariates kept
  coverage above 81% in small and about 87% in large samples. Ours was lower: `diff_x_t` 73.3-77.7% at n = 24 and
  58.6-61.6% at n = 312; `diff_x_spline` 53.9-57.6% at n = 312. At n = 312, panel FGLS (panel-specific AR(1)) reached
  94.5% coverage under homoscedastic parallel trends while Driscoll-Kraay SEs reached 85.4% (CITS) and 87.5% (DiD); the
  paper found DK-based models the most robust. Our FGLS models exactly the AR(1) process that generated the data,
  which favours it.
* **Small heteroscedastic samples.** The paper reports 14-16% bias at n = 24 for CITS/DiD with time terms; our biases
  there are within Monte Carlo error of zero (e.g. CITS 0.082, MCSE 0.082).
* **Non-linear control-only trend.** The paper's Appendix A9 finds the ITS of the difference with splines best, with
  bias falling to 0.0117 at n = 312. Our pre-specified trend `sin(3 pi u)` has equal pre- and post-interruption means,
  so the level-only DiD and the ITS of the difference without a time term were unbiased under it, and `diff_x` had lower
  bias than the spline models at every n (homoscedastic: 0.078 to 0.006 vs `diff_spline` 0.098 to 0.013). In a
  sensitivity analysis added after seeing that result (`sin(2.5 pi u)`, unequal means; post hoc), the spline models had
  lower bias than DiD and the linear-trend models (homoscedastic: about 0.06-0.11 vs 0.62-0.71 for DiD and 1.3-1.5 for
  CITS), but their bias did not fall with n and `diff_x_spline` coverage dropped to 51% at n = 312; panel FGLS had lower
  bias at large n (`did_fgls_t` about 0.04 at n >= 120). So we only partly reproduce A9.

**Extensions** (figure below; tables in [docs/results_tables.md](docs/results_tables.md))

![extensions](docs/figures/extensions.png)

* **Irregular trends** (panels a and b): see "Where we differ" above; panel b is the post hoc shape.
* **Newey-West SEs for the ITS of the difference** (paper section 4.3 suggestion). At n = 312, coverage of `diff_x`
  (parallel trends) and `diff_x_t` rose from 56-62% to 83-87%, and `diff_x_spline` from 51-60% to 75-80%; `diff_x`
  under unparallel trends stays poor because it is biased. They did not help at n = 24 and lowered coverage of the
  AIC-spline model there (panel c). The default lag length floor(4 (T/100)^(2/9)) (2 at n = 24, 5 at n = 312) is short
  for rho = 0.7, so this is a weak version of the correction; an AR(1) error model for the differenced series was not tried.
* **Pre-trend test power** stays low with heteroscedastic noise (8.6-10.0% at n = 24 for a divergence the homoscedastic
  test detects 82% of the time), supporting the paper's point that non-parallel trends are often undetectable (panel d).
* **Knot at the interruption.** With a midpoint interruption Harrell's middle knot is already within half a time step of
  it, so moving it changed little; false-positive rates at tau = 0 (1 - coverage) were driven by AIC selection, not
  placement ([results/ext_knots.json](results/ext_knots.json)).
* **Count outcomes (Poisson).** With White SEs, the ITS of the difference with covariates and a linear trend kept
  94.3-94.8% coverage (n = 24 and 312), parallel and unparallel ([results/ext_poisson.json](results/ext_poisson.json)).

## Reproduce

```bash
pip install -e ".[dev,experiments]"
python experiments/calibrate_dgp.py          # ~2 min
python experiments/run_simulation.py         # ~35 min on 2 CPU cores (all parts)
python experiments/make_report.py            # figures, tables, summary.json
```

Seeds are fixed per cell. No external data are used. In the fixed-knot table, the irregular-trend rows compare against
AIC runs with different seeds (the paper-grid rows use the same datasets). Model SE is the root mean squared SE
(Morris et al. 2019; the paper describes the average SE); the MCSE of the SE ratio ignores the covariance of its parts.

## Limitations

* Simulation results hold for this data-generating process only; values not in the paper's main text are our choices.
* One intervention and one control series, level change only, interruption at the midpoint.
* Splines: knots chosen by AIC by default because the paper did so; `Options(knots=3)` gave close to nominal coverage
  in the ITS of the difference in our scenarios except small heteroscedastic samples.
* The tool estimates associations under stated assumptions; it cannot show that those assumptions hold.

## How to cite

Technical note (PDF, CC BY 4.0): [10.5281/zenodo.25073827](https://doi.org/10.5281/zenodo.25073827).

Please cite the software (see [CITATION.cff](CITATION.cff); Software DOI: [10.5281/zenodo.25073754](https://doi.org/10.5281/zenodo.25073754) (v1.0.0; all versions: [10.5281/zenodo.25073753](https://doi.org/10.5281/zenodo.25073753))) and the source paper:

> Manca F, Mackay D, Lewsey J. Are We in Control? How Best to Include a Control Group in Interrupted Time Series
> Designs: A Simulation Study. J Eval Clin Pract. 2026;32(4):e70466. doi:10.1111/jep.70466

## Acknowledgement

Built on the design and findings of Manca, Mackay and Lewsey (2026), which is open access. Any errors in this
implementation are ours.

## Licence

MIT, Copyright (c) 2026 Hossein Boustani Hezarani / Decadentry.
