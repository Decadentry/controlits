# controlits - specification (S1, 9 Dec 2026)

## Problem
Controlled interrupted time series (CITS) and difference-in-differences (DiD) designs are widely used to evaluate public-health and
health-service interventions (including oral-health policies such as fluoridation, sugar taxes, dental contract changes or
prescribing guidance). How the control series enters the segmented regression changes bias and coverage, and the trend assumptions
behind each choice are hard to test. Manca, Mackay and Lewsey (J Eval Clin Pract 2026;32(4):e70466, doi:10.1111/jep.70466) compared
four formulations by simulation (Stata 18) and recommend the ITS of the difference between series with restricted cubic splines of time
as a robust option. There is no open Python implementation of these formulations or of the simulation study.

## Method in our words
One intervention and one control series, equally spaced, level change at a known time. Formulations (paper Table 2): (1) CITS panel
segmented regression with group-specific trends (FE, Driscoll-Kraay SE, RCS splines of time, panel FGLS with AR(1) + heteroscedastic
panels); (2) DiD panel regression with a common trend (no trend, linear, DK, spline, FGLS); (3) ITS of the difference (with/without
differenced covariates, linear trend, splines); (4) intervention ITS with the control series as a covariate; (5) uncontrolled ITS.
Paper rules: White SEs in heteroscedastic scenarios for formulations without an error model; AR(1) error model for single-series
formulations in autocorrelated scenarios; knot number by information criterion; Harrell knot percentiles.
DGP: equation 1 of the paper (after O'Neill et al. 2016), tau = 2, interruption at the midpoint, 12 scenario combinations, n = 24 ... 312.

## What we add (edges)
1. Open, tested Python package + CLI (`controlits analyse` gives a triangulation table of all 21 formulations and a pre-trend test for a CSV).
2. Reproduction of the simulation design with 1,000 repetitions (paper: 300) and Monte Carlo SEs for every performance measure.
3. Extensions named in the paper's limitations/recommendations: count (Poisson) outcomes; knot at the interruption vs Harrell
   percentiles incl. false-positive rate at tau = 0; Newey-West SEs for the ITS of the difference under AR(1) errors.
4. Every lightweight estimator cross-checked against statsmodels (OLS, HC1, Newey-West, Driscoll-Kraay).

## Data and licence
Simulated data only. No third-party data. Code MIT. The paper is open access (PMC13180462); no text or code copied. The Stata base-case
code in the paper's supplement could not be retrieved (PMC returned a reCAPTCHA page), so the DGP is rebuilt from the main text; two
parameters not given there (covariate SD, divergence of the unparallel trend) are calibrated to two pre-trend rejection rates reported
in the paper (experiments/calibrate_dgp.py) and all other values are our choices (src/controlits/dgp.py).

## Metrics
Bias (and % of tau), empirical SE, model SE (root mean squared SE), SE ratio, coverage of 95% CIs, RMSE, each with MCSE (Morris et al. 2019);
pre-trend test rejection rate.

## Acceptance criteria
Tests pass on Python 3.10-3.12; ruff clean; estimators agree with statsmodels to 1e-10; noise-free data give tau exactly for correctly
specified formulations; all reported numbers come from results/*.json; README compares with the paper qualitatively and states where
our DGP differs.

## Repo
Name `controlits`; one line: "Controlled interrupted time series in Python: compare ways to include a control series (CITS, DiD, ITS of the
difference, splines) with a reproducible simulation study". Topics: interrupted-time-series, difference-in-differences, causal-inference,
policy-evaluation, public-health, simulation-study, biostatistics, oral-health, python.
