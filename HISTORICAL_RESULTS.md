# Historical industry-portfolio volatility forecasting

This companion experiment uses historical **aggregate portfolio and factor returns**, not individual securities. It asks whether simple trailing-risk features and a small set of factor-based features improve one-month-ahead volatility forecasts. It is a reproducible modeling demonstration, not an ESG evaluation, investment recommendation, trading system, or claim of alpha.

## Reproduce

From this directory (Python 3.12; dependency versions in requirements-lock.txt):

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-lock.txt
    OMP_NUM_THREADS=2 python -m pytest -q
    OMP_NUM_THREADS=2 python public_factor_demo.py --download

On Windows, use the venv's Scripts/activate path and set OMP_NUM_THREADS through your shell. The script caches the two original archives in public_demo_data/, verifies SHA-256, parses them in memory, and writes local predictions, per-industry and pooled error metrics, fold boundaries and data provenance to results_public_demo/. Neither archives nor generated output should be committed. The download is optional if the original matching archives already exist locally.

## Source and coverage

Both data tables are public research returns from the [Kenneth R. French December 2024 historical archive](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library_202412_archive.html), copyright Eugene F. Fama and Kenneth R. French. The archive uses the final legacy CRSP FIZ format. See the [industry portfolio construction notes](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_10_ind_port.html). The project does not redistribute the original datasets; users obtain them from the source.

- Daily value-weighted returns on ten industry portfolios: NoDur, Durbl, Manuf, Enrgy, HiTec, Telcm, Shops, Hlth, Utils, Other.
- Daily Fama/French three-factor returns: market excess return, size and value factors, plus risk-free return; total market return is Mkt-RF + RF.
- Both archives: 25,901 daily rows from July 1, 1926 through December 31, 2024. The analysis starts January 2, 1990 and uses 8,817 exactly aligned daily trading dates through December 31, 2024.
- Convert source percentages to decimal returns. Treat -99.99 and -999 as missing. The selected interval contains no missing/non-finite values, duplicate dates or mismatched calendars. Require all calendar months with at least 15 observations.
- Source URLs, archive checksums, coverage, modeling boundaries and counts are recorded by run_metadata.json.

These are historical series reconstructed and revised by the data provider; historic publication timestamps and daily vintages are unavailable. Although the feature window ends a full calendar month before the signal, that does **not** establish historical real-time data availability or remove vintage revisions. The exercise demonstrates chronological methodology on the archived history, not a certified point-in-time backtest. Portfolio construction and the market factor itself may change across archive vintages. No individual-security coverage, delisting return audit, investability, transaction cost model, or benchmark excess return is implied.

## Research design

For each industry, take annualized daily-return population volatility over the subsequent calendar month as the target. Signals occur on the last trading day of a month; all input features end at the last trading day of the previous calendar month. The final available month is used only as a completed target.

Compare four fixed rules on identical rows:

1. Trailing 63-observation realized volatility (baseline).
2. Zero-mean exponentially weighted variance (lambda = 0.94), annualized.
3. Ridge regression (alpha = 1), using trailing 21/63-day realized volatility, trailing mean return, mean absolute return and EWMA.
4. Same ridge model plus 63-day market, SMB and HML volatility and trailing market beta.

The scaler and ridge model are fitted using only the training observations within each fold. Expanding annual validation forecasts cover 2000–2017. A single frozen holdout model is trained before January 1, 2018 and used throughout the 2018–2024 holdout; each training label must end strictly before the fit cutoff. No holdout tuning is performed in the reported run. This results in 4,160 aggregate panel rows, 2,160 annual validation predictions, and 830 final-holdout predictions. Final training ends December 29, 2017; first holdout signal January 31, 2018; last signal November 29, 2024 and last target December 31, 2024.

## Results of the verified historical run

Error metrics are annualized volatility in decimal units; smaller is better. For example, 0.067570 MAE corresponds to 6.757 percentage points of annualized volatility, not a returns or profit measure.

| Model | Validation MAE | Validation RMSE | Holdout MAE | Holdout RMSE |
|---|---:|---:|---:|---:|
| Trailing 63-day volatility | 0.061859 | 0.097826 | 0.080569 | 0.142159 |
| EWMA | 0.059970 | 0.094556 | 0.075155 | 0.136935 |
| Ridge, base | 0.055469 | 0.088834 | 0.067570 | 0.124674 |
| Ridge, with factors | 0.059133 | 0.091936 | 0.072327 | 0.121981 |

The base ridge model yields the lowest pooled MAE in both periods. Adding factor features worsens holdout MAE but lowers holdout RMSE relative to base ridge, suggesting a difference between typical errors and larger errors. Base ridge holdout MAE is about 16.1% lower than the trailing-63 benchmark, and factor ridge RMSE is about 14.2% lower than that benchmark. These are descriptive sample results, not significance tests. Ten industry observations per month share a calendar and common market exposures; 830 rows are not 830 independent experiments. Future work should examine per-industry and regime errors, month-level block bootstrap uncertainty, and independent vintage validation. Do not tune or reselect the reported holdout after seeing these results.

The 15 local tests (including seven existing synthetic tests) passed. They cover source format and vintage, percent conversion, missing/duplicate data, value-weighted section selection, date alignment, feature/target chronology, invariance to future input perturbations and frozen-holdout invariance to changed holdout labels.

## Relation to ESG research

The existing synthetic demonstration uses a fabricated environmental disclosure feature for pipeline validation. This historical aggregate extension intentionally excludes it. Real company-level ESG research will need survivorship-aware security returns, historical security and parent-company identity mapping, auditable public disclosure dates, units/vintages and permitted data access. None of the aggregate experiment's results establishes that ESG information predicts volatility or that any particular stock or trade is profitable.

