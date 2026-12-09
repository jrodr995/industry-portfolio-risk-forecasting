# Does historical macro information improve industry volatility forecasts?

## Result

**It did not improve this fixed comparison.** Adding four historically reconstructed macroeconomic variables to the same Ridge model's existing nine market and industry controls increased both held-out mean absolute error and root mean squared error. The result is worth reporting rather than trying to tune it away.

This is an exploratory out-of-sample comparison, not a fresh independent confirmatory test. The original benchmark's holdout results were already publicly reported before the new experiment. No model or feature selection was performed after inspecting this experiment's results.

See the [protocol frozen before evaluating these results](MACRO_AUGMENTATION_PROTOCOL.md) and the [macro vintage source and timing audit](MACRO_VINTAGE_AUDIT.md). The executable verifies the protocol hash: SHA-256 2522204e5626aabf9a8fbbfdbb8c76ddc4a88625c50d3a81bfbe91ff42f225a6.

## Fixed setup and data

- Official pinned Kenneth French aggregate value-weighted daily industry return/factor archive, unchanged construction from the historical aggregate demo. Ten aggregate industry portfolios, not individual securities. Official Philadelphia Fed RTDSM RUC, ROUTPUT and IPT pinned workbooks; vintage availability strictly before each actual final trading date of the signal month, not nominal calendar-month-end. No retrospective comparator data enters this experiment.
- The original nine market and industry controls end the preceding calendar month. The added four macro features use only the latest eligible vintage at the actual forecast origin, as defined in the frozen protocol. This means information ages differ across controls and macro series; the comparison is incremental availability, not equal recency.
- Forecast the following trading month's annualized daily return standard deviation in decimal units. The same two pipelines use StandardScaler and Ridge(alpha=1.0), then predictions are clamped to zero or above.
- 4,160 common rows (416 signal months). Training: 3,320 rows (332 months), first origin 1990-04-30, latest training target end 2017-12-29. The December 2017 origin is purged because its outcome straddles the 2018-01-01 cutoff. Evaluation: 830 rows (83 months), first origin 2018-01-31, last origin 2024-11-29, last outcome 2024-12-31. No refitting on holdout periods or tuning.
- All 1,664 macro origin-feature rows are available and their timing checks pass. Reconstructed baseline predictions match the previously reported frozen baseline exactly (maximum absolute prediction difference 0). Mutating held-out outcome values leaves both fitted predictions unchanged.

## Paired held-out errors

| Metric | Fixed factor baseline | Macro augmented | Augmented minus baseline | Relative error change | 95% descriptive block interval of absolute difference |
|---|---:|---:|---:|---:|---:|
| MAE | 0.07233 | 0.09398 | +0.02165 | +29.94% | [+0.00164, +0.05180] |
| RMSE | 0.12198 | 0.15422 | +0.03223 | +26.43% | [+0.00050, +0.07312] |

Errors and differences are annualized volatility in decimal units; 0.01 corresponds to one percentage point. Positive differences mean the augmented forecast was worse. Intervals use 5,000 fixed-seed, non-circular six-consecutive-calendar-signal-month moving-block bootstrap resamples; all ten industries stay together within each month. They quantify uncertainty under this resampling design, not independent confirmatory evidence, causal effects, or an estimate of trading profitability.

| Origin year | Paired observations | Relative MAE change | Relative RMSE change |
|---|---:|---:|---:|
| 2018 | 120 | -5.38% | -5.58% |
| 2019 | 120 | +10.62% | +9.36% |
| 2020 | 120 | +59.44% | +28.54% |
| 2021 | 120 | +45.87% | +62.14% |
| 2022 | 120 | -3.25% | -5.22% |
| 2023 | 120 | +7.99% | +6.06% |
| 2024 (Jan-Nov) | 110 | +5.33% | +3.45% |

The macro version was worse overall and in five of seven origin years, especially 2020 and 2021, but better in 2018 and 2022. This is descriptive, not a regime selection rule. The experiment does not identify a cause for the differences. The quarterly unemployment snapshots can be stale, the monthly vintage publication conventions are deliberately conservative, the same macro variables apply to all industries, and one fixed linear specification may be inadequate. No changes to the model were made in response to this result. A genuinely fresh future observation window would be required for independent validation.

## Reproduce

```sh
python -m pip install -r requirements-lock.txt -r requirements-foundation.txt
python macro_augmentation_demo.py --download --industry-dir public_demo_data --macro-dir data/macro_vintages --output results_macro_augmentation
python -m pytest -q test_macro_augmentation_demo.py
```

The executable uses the same independently verified source hashes as the existing historical and macro demos. Source bytes may change at the publisher; the code fails closed rather than silently substituting a new vintage. Local raw inputs and output predictions are ignored and not redistributed.

Outputs: paired_predictions.csv (shared rows, target and two predictions); macro_availability_audit.csv (feature values and exact source availability dates at actual forecast origins); macro_augmentation_results.json (protocol hash, summaries, coverage, paired metrics, annual breakdown, descriptive intervals). No retrospective macro diagnostic files or columns are read. No return prediction, investor holdings, portfolio strategy, alpha, or investment recommendation is claimed.

