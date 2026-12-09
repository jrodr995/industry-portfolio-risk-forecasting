# Volatility benchmark expansion: HAR-inspired, GARCH and QLIKE

## Finding

The econometric references make the comparison more informative: **no single model dominates every error measure**. On the original 2018–2024 aggregate industry holdout, GARCH(1,1) had the lowest QLIKE and closest mean-variance calibration, while nine-control Ridge retained the lowest volatility RMSE and variance MSE. Five-control Ridge had the lowest volatility MAE. The GARCH-vs-factor QLIKE difference's descriptive block interval spanned zero. These are exploratory comparisons on a repeatedly examined historical holdout, not independent confirmation or a reason to choose a trading model.

See [pre-results protocol](HAR_GARCH_PROTOCOL.md), SHA-256 152f9b2b3e1701f4385b42581c55f86c06f472ebe73df62f75028cb127218de9. No results-driven model changes or parameter tuning were performed.

## Research motivation and scope

- [Corsi (2009), A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001) motivates heterogeneous time-horizon volatility predictors. Our model is HAR-inspired, not a literal HAR-RV replication: only daily close-to-close returns are available; there is no intraday realized variance input.
- [Hansen and Lunde (2005), A forecast comparison of volatility models: does anything beat a GARCH(1,1)?](https://doi.org/10.1002/jae.800) motivates comparing additional complexity against a conventional variance model.
- [Patton (2011), Volatility forecast comparison using imperfect volatility proxies](https://doi.org/10.1016/j.jeconom.2010.03.034) motivates scoring variance forecasts using MSE and QLIKE under specified proxy assumptions. Our centered future monthly variance is noisy and not established as conditionally unbiased for GARCH conditional variance; the paper's theoretical robustness guarantees are not asserted for this proxy.
- [Kilic, Federal Reserve FEDS 2025-061r1, revised September 2026](https://www.federalreserve.gov/econres/feds/linear-and-nonlinear-econometric-models-against-machine-learning-models.htm) compares econometric and machine-learning methods using high-frequency realized volatility. It motivates simple credible benchmarks, not direct comparability to our aggregate data or evidence that one model family always wins.

## Fixed setup

Ten value-weighted industry portfolios from the pinned official December 2024 FIZ research archive, not individual securities. The same original target is the population standard deviation of next-calendar-month daily returns annualized by sqrt(252); variance target is its square. The four reference forecasts are unchanged.

Training: 3,320 industry/origin rows, with origin and target end strictly before Jan 1, 2018; latest training target Dec 29, 2017. Evaluation: 830 identical industry/origin rows, 83 months from Jan 2018 through Nov 2024, final target Dec 2024. Every model's most recent input daily return ends at the original prior-calendar-month-end feature date, deliberately not the origin month. This is historical reconstruction from a pinned aggregate return series, not an independently certified realtime feed.

### HAR-inspired model

Use the log of annualized mean daily squared returns over the trailing 5, 21 and 63 trading days, all ending at the original feature_end. Fit pooled OLS with an intercept on log annualized centered target variance and training rows only. Convert back to variance with exp of fitted log variance multiplied by the train-only mean exp(residual), then apply the fixed numerical floor if needed. This smearing correction estimates a mean-scale forecast without using holdout residuals. Fitted coefficients (5,21,63 days): 0.04823, 0.24764, 0.46423; intercept -0.98086, smearing factor 1.33710. No industry-specific intercepts or hyperparameter selections.

### GARCH(1,1)

Per-industry conditional variance model h_t = omega + alpha r_(t-1)^2 + beta h_(t-1), zero mean. Each fit uses 7,056 daily percentage-unit returns through Dec 29, 2017. Initial conditional variance is mean squared returns from first 63 training days. Fit Gaussian quasi-likelihood with constrained SciPy SLSQP, fixed start (0.05 times training variance, 0.05, 0.90), omega bounds [1e-9,100 times training variance], alpha and beta [0,.999], alpha+beta<=.999, ftol=1e-12, maxiter=1,000. All ten fits converged; alpha range 0.06419–0.09606, beta 0.90290–0.93478. Some sums approach the imposed stationarity bound, so long-run forecasts are sensitive to persistent variance. No alternate starting point or retry was chosen.

At each feature_end the recursion consumes actual return observations only through that date. Then project future expected variances without future returns: skip 21 trading-day steps and average conditional variance over forecast steps 22–42. Multiply by 252 and divide by 10,000 to annualize and return from percent-squared to decimal-squared. The fixed 21+21 horizon approximates variable calendar-month trading-day counts, avoids using future trading schedules, and the zero-mean conditional variance is not identical to centered realized sample variance.

## Overall out-of-sample comparison

Annualized volatility errors are decimal units (0.01 = one percentage point). Variance MSE is squared annualized decimal-variance error. QLIKE is dimensionless; calibration is average predicted variance / average target variance (1 is mean calibration, not proof of conditional calibration).

| Fixed model | Vol MAE | Vol RMSE | Variance MSE | QLIKE | Calibration ratio |
|---|---:|---:|---:|---:|---:|
| Trailing63 | 0.08057 | 0.14216 | 0.018020 | 1.35924 | 1.01476 |
| EWMA | 0.07515 | 0.13694 | 0.018954 | 1.02637 | 1.00811 |
| Five-control Ridge | **0.06757** | 0.12467 | 0.014759 | 0.85526 | 0.74770 |
| Nine-control Ridge | 0.07233 | **0.12198** | **0.014006** | 0.68194 | 0.94127 |
| HAR-inspired | 0.07100 | 0.12368 | 0.014059 | 0.81677 | 0.85809 |
| GARCH(1,1) | 0.07549 | 0.13121 | 0.017945 | **0.63386** | **0.99757** |

QLIKE = actual variance / forecast variance − log(actual variance / forecast variance) − 1. Zero is perfect; the formula penalizes variance underforecasting more heavily than comparable overforecasting. Fixed positive numerical floor 1e-8 in annualized decimal-variance units, applied for ratio scoring and log/positive HAR transforms. None of the 830 realized targets or six models' predictions were below QLIKE floor; no HAR training target or predicted variance required flooring.

### Paired QLIKE change versus nine-control Ridge

| Fixed model | Mean paired difference (negative is better) | 95% descriptive moving-block interval |
|---|---:|---:|
| Trailing63 | +0.67730 | [+0.00263,+1.82910] |
| EWMA | +0.34442 | [-0.00906,+0.86943] |
| Five-control Ridge | +0.17331 | [-0.02438,+0.48570] |
| HAR-inspired | +0.13482 | [-0.01984,+0.36534] |
| GARCH(1,1) | -0.04809 | [-0.18718,+0.03433] |

5,000 seeded six-calendar-month moving-block draws; noncircular blocks preserve all ten industries within a month, resample consecutive origins and truncate to original month count. These are descriptive percentile intervals, not multiplicity-adjusted significance tests, not independent confirmation. GARCH improved point QLIKE about 7.05% relative to factor Ridge but had worse volatility errors; its interval spans zero.

### Fixed stress diagnostic

The outcome threshold is pre-specified realized target_vol >= 0.30, not an origin feature or trading rule; 118 high-volatility rows and 712 other rows. QLIKE:

| Model | High-volatility | Other rows |
|---|---:|---:|
| Trailing63 | 7.32435 | 0.37065 |
| EWMA | 4.94178 | 0.37746 |
| Five-control Ridge | 4.48323 | 0.25399 |
| Nine-control Ridge | 3.28526 | **0.25050** |
| HAR-inspired | 4.08857 | 0.27453 |
| GARCH(1,1) | **2.89360** | 0.25935 |

GARCH was best by QLIKE on the high-volatility rows, while nine-control Ridge retained lower vol RMSE there (0.27265 vs 0.28319). This illustrates metric-dependent tradeoffs and the value of reporting variance losses, not a regime selection rule. Mean variance calibration does not imply well-calibrated conditional forecasts, and none of the results are security-level/portfolio predictions, a trading strategy, investment advice, or alpha evidence.

## Reproduce

```sh
python -m pip install -r requirements-lock.txt
python har_garch_demo.py --download --data-dir public_demo_data --output results_har_garch
python -m pytest -q test_har_garch_demo.py
```

Reuses the exact official source pins and unchanged aggregate panel construction in the historical demo; no new dependency (SciPy already pinned). Outputs ignored: har_garch_predictions.csv, har_garch_results.json (coefficients, GARCH fit metadata, coverage, metrics, stress slices and intervals). Source returns and prediction rows remain local; no raw data redistributed. Synthetic tests cover manual variance recursion/projection, nonstationarity and degenerate fit failure, held-out mutation invariance for parameters and predictions, causality of features, exact calendar blocks and QLIKE properties.

