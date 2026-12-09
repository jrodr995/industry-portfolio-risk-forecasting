# Industry Portfolio Risk Forecasting

**Can transparent, backward-looking models improve one-month-ahead realized-volatility forecasts?**

This independent research project explores risk forecasting with reproducible data pipelines, simple baselines and machine learning. It grew out of an interest in environmental information and portfolio risk; it is not associated with a financial firm or an investment recommendation.

## At a glance

| Historical demonstration | Result |
|---|---:|
| Daily trading dates | 8,817 (1990–2024) |
| Value-weighted US industry portfolios | 10 |
| Out-of-sample predictions | 2,990 |
| Frozen holdout predictions | 830 (2018–2024) |
| Automated tests | 15 passed |
| Best holdout MAE | 0.067570 (base ridge model) |

The historical experiment is retrospective, using a fixed public archival dataset. A separate synthetic experiment tests the mechanics of publication-date-aware environmental features. No individual securities or real environmental disclosures are used.

## Historical findings

The target is the annualized volatility of daily portfolio returns during the following calendar month. All features end one full calendar month before the signal, and training labels must be fully observed strictly before each model's training cutoff.

| Model | Frozen holdout MAE | Frozen holdout RMSE |
|---|---:|---:|
| Trailing 63-day volatility | 0.080569 | 0.142159 |
| Exponentially weighted volatility | 0.075155 | 0.136935 |
| Ridge, base features | **0.067570** | 0.124674 |
| Ridge, with factor features | 0.072327 | **0.121981** |

The base ridge model achieved 16.1% lower MAE than the trailing-63 baseline. The factor-augmented model achieved the lowest RMSE, but its MAE was worse than the base ridge model. The finding is deliberately mixed: additional features are not automatically beneficial.

Errors describe annualized volatility, not investment returns. There is no claim of statistical significance, alpha, profitability, or investability. Industry portfolios share market exposure, so the observations are not independent. The data provider reconstructs historical returns; the archived data do not provide true contemporaneous release vintages.

[Historical methods, data sources, full results and caveats](HISTORICAL_RESULTS.md)

## Two separate experiments

### 1. Historical aggregate risk

The public December 2024 [Kenneth R. French archive](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library_202412_archive.html) supplies value-weighted industry portfolio daily returns and Fama/French three-factor daily returns. Its underlying CRSP legacy FIZ vintage is fixed; downloaded files are verified with SHA-256. No source data are redistributed.

- Validates date alignment, units, data coverage and missing-value markers.
- Builds lagged trailing-risk and factor features.
- Compares fixed volatility baselines and regularized regression using expanding annual evaluation windows.
- Fits models once before January 2018 for the entirely frozen final holdout.
- Produces per-industry error metrics, prediction dates and fit-boundary audit tables.

### 2. Synthetic environmental disclosure scaffold

A deterministic simulation creates fabricated daily market returns and delayed environmental disclosures with planted relationships. It tests publication-aware as-of joins, feature ablation, rolling forecasts, model preprocessing and train-label purging without requiring licensed security-level data.

This experiment is **not historical evidence**. The synthetic environmental feature is deliberately unrelated to real companies or actual EPA disclosures. [Synthetic results](SYNTHETIC_RESULTS.md)

## Reproduce

Use Python 3.12 in a virtual environment. Exact dependencies from the verified run are in requirements-lock.txt. A compatible-version fallback is in requirements.txt.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-lock.txt
    OMP_NUM_THREADS=2 python -m pytest -q
    OMP_NUM_THREADS=2 python public_factor_demo.py --download
    OMP_NUM_THREADS=2 python experiment.py --output results_synthetic

On Windows, activate the environment using .venv\Scripts\activate and set the OMP_NUM_THREADS variable through your shell. If the original archives have already been downloaded, omit --download. The script never silently accepts a changed source hash. The verified historical run was repeated from an empty data cache with byte-identical metrics and metadata.

The generated directories remain local and are not tracked by Git:

- public_demo_data/ — downloaded archival inputs.
- results_public_demo/ — historical predictions, fold audit, metrics and run metadata.
- results_synthetic/ — synthetic predictions, fold audit, metrics and run metadata.

## Repository structure

- public_factor_demo.py — archived-data adapter and historical aggregate experiment.
- experiment.py — synthetic environmental-feature research scaffold.
- test_public_factor_demo.py and test_experiment.py — offline unit and regression tests.
- HISTORICAL_RESULTS.md and SYNTHETIC_RESULTS.md — detailed results and reproducibility notes.
- requirements-lock.txt and requirements.txt — environment specification.

## Next research steps

1. Quantify uncertainty with month-level block-bootstrap or other dependence-aware inference; examine regime and per-industry performance without retuning the reported holdout.
2. Verify permitted security-level total-return coverage, point-in-time identifiers, classifications, corporate actions and delistings.
3. Build an environmental disclosure input using source release timestamps, historical facility-to-parent mapping, consistent units and data vintages. Public [EPA GHGRP](https://www.epa.gov/ghgreporting) and [SEC financial statement datasets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) are candidate sources, not part of the reported experiment.
4. Evaluate the incremental environmental feature on a genuinely independent security-level risk experiment before making any related claims.

This repository is an educational and recruiter-facing research demonstration. It is not financial advice.

