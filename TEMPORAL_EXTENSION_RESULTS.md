# Temporal extension: evaluating frozen industry forecasts in the CIZ era

## Main finding

On a new-to-this-project historical evaluation window, **the fixed macro augmentation produced no convincing improvement**: paired MAE was 1.75% lower, while RMSE was 0.20% higher, and both descriptive uncertainty intervals spanned zero. This differs from the substantial deterioration in 2018–2024 but does not establish a reliable gain. Among the four non-macro references available on the entire new window, the original nine-control Ridge achieved the lowest MAE and RMSE.

This is a retrospective evaluation of already elapsed, previously unexamined outcomes for these fixed models, **not** a prospective live trial. The source archive retrospectively reconstructs daily return histories; historically released-by-date financial data are not independently certified.

## Protocol and data availability

The [strict original protocol](TEMPORAL_EXTENSION_PROTOCOL.md) was recorded before retrieving new return outcomes (SHA-256 f8791be9c35fbd184890df032e1044c12fbd4eb1ca4f374fb20d93a95c5811a3). Its complete macro availability condition failed, without producing extension loss metrics. The [explicit pre-outcome amendment](TEMPORAL_EXTENSION_AMENDMENT.md) (SHA-256 ee4ca61c86ec55cc5536c0b121f85954612c2772459480425d76aa99f9489e61) retains the entire window for four non-macro references and evaluates macro only on identical matched complete months. The executable verifies both hashes.

The [BLS official release schedule](https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm) confirms the October 2025 household survey was not collected because of the lapse in federal appropriations and will not be collected retrospectively. RUC26Q1 (eligible February 15, 2026) has Jan2026 observations but cannot calculate the exact three-month change relative to missing Oct2025. This excludes Feb 27, Mar 31, Apr 30 2026 origins from the paired comparison only (30 industry rows). No interpolation, substitute lags, fills or alternative model fit. The complete-case paired estimand is conditional on macro availability; it is not a full-window macro performance estimate.

- Training: unchanged original December 2024 FIZ archive, 3,320 rows and 332 signal months; both training origin and target end before 2018-01-01, latest training target end 2017-12-29. Model coefficients not refit to CIZ. All original predictions reproduced exactly (maximum absolute difference 0).
- Fixed new origins Jan 31 2025–Aug 31 2026 (20 months, actual last trading dates); February 2025 through September 2026 complete next-month targets (last target Sept 30). Full 200 industry rows; matched 170 rows/17 months. No use of October 2026 outcomes although the pinned archive contains a later data vintage.
- Same target, lagged market/industry control construction, scaler, Ridge(alpha=1.0), nonnegative prediction clamp and macro as-of policy as earlier work. Each macro availability date is strictly before the actual signal date. Extension financial predictors and targets use a single contiguous CIZ history, not a splice across FIZ/CIZ. No retrospective macro diagnostic inputs.

## Results

Annualized volatility prediction error in decimal units (0.01 = one percentage point). Lower is better.

| Fixed model | Full-window MAE (200 rows) | Full-window RMSE | Matched MAE (170 rows) | Matched RMSE |
|---|---:|---:|---:|---:|
| Trailing 63-day volatility | 0.07264 | 0.11054 | 0.07871 | 0.11845 |
| Fixed EWMA | 0.06978 | 0.10540 | 0.07388 | 0.11207 |
| Five-control Ridge | 0.05891 | 0.09552 | 0.06188 | 0.10137 |
| Nine-control Ridge (factor baseline) | 0.05667 | 0.08705 | 0.05972 | 0.09212 |
| Thirteen-control Ridge (+macro) | unavailable | unavailable | 0.05868 | 0.09230 |

Matched comparison:

| Metric | Macro minus factor baseline | Relative change | 95% descriptive calendar-block interval |
|---|---:|---:|---:|
| MAE | -0.001043 | -1.75% | [-0.002660, +0.002774] |
| RMSE | +0.000182 | +0.20% | [-0.001224, +0.002770] |

2025 matched origins (120 rows): MAE -0.55%, RMSE +0.71%. 2026 matched origins (50 rows, not all months): MAE -4.90%, RMSE -2.00%. These small differences are not an actionable regime rule. The block bootstrap samples six consecutive calendar months across the complete 20-month grid, preserving missing months and all industries together; computes losses only over available months (9–20 per draw), 5,000 fixed-seed draws. The short time span, overlapping information windows, cross-industry dependence, and clustered missingness make percentile intervals weak descriptive diagnostics, not confirmatory inference.

## Archive drift: FIZ versus CIZ

The current [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) explains that the January 2025 release transitioned from CRSP FIZ to CIZ. Monthly return construction changed from month-end dividend reinvestment to daily compounding with reinvestment on ex-dates. Our targets are computed from daily returns, so that monthly convention is context, not by itself an explanation for daily differences. The publisher also reconstructs full historical returns at updates, and database revisions can change history.

Official [December 2024 FIZ archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html) pins remain unchanged. Current archive pins retrieved 2026-12-09 at approximately 20:32:38 UTC, both publisher headers 202610:

| Daily research file | SHA-256 |
|---|---|
| 10_Industry_Portfolios_daily_CSV.zip | 2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231 |
| F-F_Research_Data_Factors_daily_CSV.zip | 22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa |

1990–2024 matched daily overlap: 8,817 observations per file, zero unmatched dates. Across industry columns, mean absolute daily return changes ranged from 0.0000345 to 0.0002101 decimal return (0.345 to 2.101 basis points); largest single difference 0.0118. Across factor columns, mean absolute differences ranged from 0.0000169 to 0.0001675, largest 0.0056. These differences are inter-archive observations, not format-only causal attribution.

The previous 2018–2024 holdout replay has 830 identical origin/industry keys. 684 targets changed by more than 1e-12; average absolute target difference 0.000256, maximum 0.004732. All four macro features were identical across versions; financial predictor distributions differed (e.g. average absolute vol63 difference 0.000195; maximum 0.003105). Without refitting, factor baseline FIZ MAE/RMSE 0.07233/0.12198 vs CIZ replay 0.07243/0.12202; macro MAE/RMSE 0.09398/0.15422 vs 0.09412/0.15429. This separate replay confirms the earlier finding is stable to this archive substitution; it is not another independent test.

## Reproduce

```sh
python -m pip install -r requirements-lock.txt -r requirements-foundation.txt
python temporal_extension_demo.py --download --fiz-dir public_demo_data --ciz-dir data/temporal_extension --macro-dir data/macro_vintages --output results_temporal_extension
python -m pytest -q test_temporal_extension_demo.py
```

Python 3.12.3; NumPy 2.5.5; pandas 2.3.3; scikit-learn 1.9.0. Data sources are official publicly downloadable research summaries, not a direct CRSP subscription or security-level dataset. The French library identifies copyright holders Eugene F. Fama and Kenneth R. French; raw files, derived daily values and prediction rows are not redistributed. Source hashes are mandatory; future publisher updates fail closed unless the pinned bytes are available locally.

Outputs: full_reference_predictions.csv, matched_predictions.csv, extension_macro_availability.csv (all expected feature/origin rows including missing statuses), temporal_extension_results.json (source pins, protocol hashes, exclusion reasons, aggregate scores, separate drift audit, timing coverage, package versions). All outputs and raw archives are ignored by version control. The current result supports retaining a simple factor benchmark, not an investment strategy, holdings, stock-level forecasts, or alpha claim.

