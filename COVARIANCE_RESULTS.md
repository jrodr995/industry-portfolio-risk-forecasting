# Multi-industry covariance and fixed-portfolio volatility forecasts

## Main finding

A covariance forecast built by combining the original nine-control Ridge marginal-volatility forecasts with strictly historical correlations had the lowest mean covariance matrix error and lowest volatility MAE, RMSE and QLIKE across all three predeclared hypothetical exposure vectors on this sample. It did **not** forecast correlations better than trailing covariance: those correlations are the same by construction. The difference comes from scaling marginal risks, not from new covariance dynamics. Ledoit-Wolf shrinkage modestly reduced matrix error while worsening equal-weight QLIKE.

This is an exploratory result on the already-examined 2018–2024 aggregate holdout. It is not a live portfolio backtest, independent confirmation, an optimized allocation, investment recommendation, security-level result or evidence of alpha.

[Protocol frozen before computation](COVARIANCE_PROTOCOL.md), SHA-256 7c761fa9431ba8944545b64b0afc0d594907d56b4ffd2d5d921db804b036ae05.

## Research design

Covariance matters because risk depends on the interaction of exposures, not just the volatility of each asset in isolation. [Ledoit and Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X(03)00096-4) motivates shrinking a sample covariance toward a scaled identity, particularly when sample estimates are noisy. Their [practitioner discussion](https://ledoit.net/honey_abstract.htm) motivates testing shrinkage rather than assuming sample covariance is ideal, but the practitioner paper discusses a constant-correlation target; here the implemented sklearn LedoitWolf estimator uses a scaled identity. This is a specific small ten-industry, 63-day rolling-window forecasting experiment, not a replication of their portfolio optimization research.

- Use unchanged official Kenneth French December 2024 FIZ daily value-weighted ten-industry series and three-factor archive, exact prior source hashes.
- 83 origins Jan 2018–Nov 2024, next-calendar-month targets through Dec 2024. Same actual trading origin and prior-calendar-month-end feature dates as the existing historical benchmark; no returns from the origin month or later are inputs. Nine-control Ridge trained on the original 3,320 rows, with both signal and target end strictly before Jan 1, 2018 (latest train target Dec 29, 2017). Fixed no refit; no covariance or allocation model selection.
- Realized target covariance is 252 times the centered population covariance of next month's daily returns. Its diagonal agrees with the original centered volatility targets squared. All ten industries and all forecast models share the same 83 origins. Data represent aggregate research portfolios, not stock constituents or actual investor holdings.
- Trailing63: centered 63-day sample covariance / n, annualized 252.
- EWMA: zero-mean outer-product recursion, 0.94 historical weight and 0.06 current-return weight, initialized to the first return outer-product, annualized 252.
- LedoitWolf: centered rolling 63-day sklearn LedoitWolf estimator, scaled identity shrinkage, annualized 252. Shrinkage intensity calculated only from that past window; min 0.0473, median 0.0943, max 0.2072.
- Ridge-scaled correlation: past trailing63 correlation matrix R, D diagonal of nonnegative originally frozen nine-control Ridge forecasts in annual volatility units, covariance D R D. Positive semidefinite if R is PSD; no eigenvalue clipping, matrix repair, or future correlation data. The four methods are not forecasts of expected returns.

## Matrix forecast comparison

Mean Frobenius norm of forecast-minus-target covariance (annualized decimal-variance units), equal weighting over months. Correlation MAE averages the 45 unique off-diagonal pairs, then months.

| Forecast | Frobenius error | Correlation MAE | Mean forecast correlation | Realized mean correlation |
|---|---:|---:|---:|---:|
| Trailing63 | 0.45792 | 0.22380 | 0.54781 | 0.51858 |
| EWMA | 0.44415 | 0.22753 | 0.54329 | 0.51858 |
| LedoitWolf | 0.44301 | 0.23174 | 0.47572 | 0.51858 |
| Ridge-scaled correlation | **0.37902** | **0.22380** | 0.54781 | 0.51858 |

Ridge scaling improves mean matrix error 17.23% relative to trailing; LedoitWolf 3.26%. The trailing/ridge correlation errors are mathematically identical, up to floating-point roundoff.

All 415 matrices (83 realized and 332 forecasts) passed symmetry and PSD tests with 1e-10 tolerance. No singular or near-singular matrix occurred (minimum eigenvalue <=1e-10 criterion); minimum eigenvalues observed over the period:

| Matrix | Minimum eigenvalue |
|---|---:|
| Realized | 0.00017881 |
| Trailing63 | 0.00083339 |
| EWMA | 0.00059294 |
| LedoitWolf | 0.00213466 |
| Ridge-scaled correlation | 0.00092748 |

No eigenvalue repair or negative portfolio-variance roundoff was required.

## Fixed hypothetical exposure vectors and portfolio risk

All portfolio weights are set before results. Equal-weight: 10% in each industry (net/gross 1). Energy-concentrated: 50% Enrgy, other nine 50%/9 each (net/gross 1). Zero-net long-short: +0.50 HiTec, +0.50 Hlth, -0.50 Enrgy, -0.50 Utils, zero others (net 0, gross 2). Zero net does not mean zero equity beta or zero risk. These are hypothetical fixed mathematical exposures, not holdings, recommendations, traded allocations or performance calculations.

Forecast variance = w'Σw; volatility = sqrt(variance). Lower errors are better. Volatility is decimal annualized (0.01 corresponds to one percentage point), variance MSE in squared annualized decimal-variance units; QLIKE dimensionless. Mean calibration ratio = mean predicted variance / mean realized variance (1 is mean calibration). Numerical variance floor 1e-8 solely for QLIKE; no actual or forecast portfolio variance triggered it.

| Exposure | Model | Vol MAE | Vol RMSE | Variance MSE | QLIKE | Calibration |
|---|---|---:|---:|---:|---:|---:|
| Equal-weight | Trailing63 | 0.07488 | 0.13519 | 0.011707 | 2.22872 | 1.03318 |
| Equal-weight | EWMA | 0.06899 | 0.12851 | 0.012270 | 1.51260 | 1.01383 |
| Equal-weight | LedoitWolf | 0.07339 | 0.13344 | 0.011255 | 2.45908 | 0.96348 |
| Equal-weight | Ridge-scaled | **0.06475** | **0.11459** | **0.009016** | **1.15891** | 0.91867 |
| Energy-concentrated | Trailing63 | 0.08033 | 0.14883 | 0.021380 | 1.33185 | 1.03829 |
| Energy-concentrated | EWMA | 0.07534 | 0.14169 | 0.022249 | 0.98842 | 1.01754 |
| Energy-concentrated | LedoitWolf | 0.07803 | 0.14702 | 0.020645 | 1.45136 | 0.97765 |
| Energy-concentrated | Ridge-scaled | **0.06661** | **0.12711** | **0.016645** | **0.81807** | 0.88589 |
| Zero-net long-short | Trailing63 | 0.05225 | 0.07479 | 0.001434 | 0.47303 | 1.00519 |
| Zero-net long-short | EWMA | 0.05530 | 0.07701 | 0.001584 | 0.48995 | 0.98565 |
| Zero-net long-short | LedoitWolf | 0.05260 | 0.07473 | 0.001469 | 0.42889 | 1.04762 |
| Zero-net long-short | Ridge-scaled | **0.05064** | **0.07002** | **0.001253** | **0.30722** | 1.06935 |

Each vector evaluated at identical 83 origins. Ridge scaling reduced equal-weight portfolio RMSE approximately 15.24%, but average predicted equal-weight variance is 8.13% below observed mean. Good relative loss does not establish ideal calibration.

### Paired descriptive block intervals

5,000 fixed-seed six-consecutive-month noncircular block bootstrap samples, all industry-level matrix/portfolio components kept within each month. Mean paired difference (forecast minus trailing63 loss); negative = lower error.

| Model | Frobenius difference | 95% descriptive interval | Equal-weight QLIKE difference | 95% descriptive interval |
|---|---:|---:|---:|---:|
| EWMA | -0.01377 | [-0.08015,+0.03751] | -0.71612 | [-2.06587,+0.02724] |
| LedoitWolf | -0.01491 | [-0.03424,-0.00451] | +0.23036 | [+0.00532,+0.55173] |
| Ridge-scaled | -0.07890 | [-0.22295,-0.00152] | -1.06982 | [-2.69041,-0.04326] |

Intervals summarize the chosen resampling design; they do not account for repeated evaluation of this historically seen window, model comparisons, or all forms of serial dependence. No independent significance claim.

### Stress diagnostic

The predeclared ex-post realized equal-weight annualized volatility >=0.30 split yielded only 3 stress months (80 nonstress). These are not trading signals. Mean realized correlation across industries rose from 0.50639 nonstress to 0.84364 stress; historical forecasts lagged this increase (stress mean trailing/ridge 0.67239, EWMA 0.71534, LedoitWolf 0.57463).

| Forecast | Stress Frobenius (3) | Nonstress Frobenius (80) | Stress equal-weight QLIKE | Nonstress equal-weight QLIKE |
|---|---:|---:|---:|---:|
| Trailing63 | 4.20362 | 0.31746 | 43.78156 | 0.67049 |
| EWMA | 3.73771 | 0.32064 | 24.52747 | 0.64955 |
| LedoitWolf | 4.14568 | 0.30416 | 48.31097 | 0.73964 |
| Ridge-scaled | 3.41682 | 0.26511 | 21.44638 | 0.39813 |

Losses remain high in stress months despite the relative improvement; three stress months are insufficient to generalize. Shrinking toward identity reduces estimated correlation and can understate common risk during correlated shocks.

## Euler risk contribution example: fixed November 2024 origin

For a fixed exposure vector and forecast covariance, marginal volatility sensitivity = Σw / σ; component volatility = w_i × marginal_i. Euler identity: component contributions sum to σ, fraction contributions sum to 1. Negative components are possible for diversification; the specific example below had no negative components. Synthetic test fixtures separately verify the identity with negative components.

| Vector | Predicted annualized volatility | Largest contribution(s) |
|---|---:|---|
| Equal-weight | 11.97% | Durbl 10% exposure contributes 20.04% of predicted volatility; HiTec 12.18% |
| Energy-concentrated | 12.38% | Enrgy 50% exposure contributes 62.85% of predicted volatility |
| Zero-net long-short (gross 2) | 16.72% | HiTec 37.89%, Enrgy 24.06%, Hlth 22.22%, Utils 15.83% |

These are model-implied decompositions for fixed illustrative vectors at one previously declared origin, not portfolio recommendations. The full decomposition sums to each predicted volatility within tolerance 1e-10. Contributions depend on all exposures and the estimated covariance, not simply their weights.

## Reproduce

```sh
python -m pip install -r requirements-lock.txt
python covariance_risk_demo.py --download --data-dir public_demo_data --output results_covariance
python -m pytest -q test_covariance_risk_demo.py
```

Existing verified data providers and package pins, no added dependencies. Outputs remain ignored: matrix_loss_rows.csv, portfolio_loss_rows.csv, matrix_psd_audit.csv, covariance_results.json. Only summary metrics and fixed-vector explanation are documented; no individual forecast covariance matrices, raw returns or provider archives redistributed. Synthetic checks verify centered covariance diagonal, PSD and symmetry, exact actual trading-month boundaries, future mutation invariance, shrinkage and Ridge marginal consistency, Euler identities and calendar block mechanics. Forecast target remains an uncertain finite-sample centered covariance of daily aggregate returns; no intraday covariance, individual-security PIT, execution, transaction costs or investment returns.

