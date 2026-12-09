# Changelog

## 1.0.0 (2026-12)
- First public release: 21 formulations for including a control series in segmented regression (CITS, DiD, ITS of the
  difference, control as covariate, uncontrolled ITS), restricted cubic splines with AIC knot selection, HC1,
  Newey-West, Driscoll-Kraay and FGLS errors, pre-trend test, CLI (`analyse`, `demo`, `simulate`).
- Simulation study following Manca, Mackay and Lewsey (J Eval Clin Pract 2026; doi:10.1111/jep.70466) with 1,000
  repetitions per cell and Monte Carlo SEs; extensions (Poisson counts, knot placement, fixed knot number,
  Newey-West for the differenced series, non-linear control-only trends).
- 24 tests, estimators cross-checked against statsmodels.
