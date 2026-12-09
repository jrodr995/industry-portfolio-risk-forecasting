# Industry Portfolio Risk Forecasting

**Can transparent, backward-looking models improve one-month-ahead realized-volatility forecasts?**

This independent research project explores risk forecasting with reproducible data pipelines, simple baselines and machine learning. It grew out of an interest in environmental information and portfolio risk; it is not associated with a financial firm or an investment recommendation.

## Stock-level extension

A separate [stock-level risk benchmark](STOCK_RISK_RESULTS.md) uses the openly licensed Open Source Asset Pricing release. On 819,513 held-out stock-months (15,175 distinct securities), the characteristic ridge reduced RMSE by 14.6% but increased MAE by 2.0% relative to persistence. This is retrospective and conditional on observed next-month volatility, not an alpha or environmental-signal claim.

A [dependence-aware uncertainty audit](STOCK_RISK_UNCERTAINTY.md) extends those frozen predictions: the 14.59% RMSE reduction has a descriptive 95% paired month-block interval of 12.86–16.28% lower error; the MAE interval crosses zero. No holdout tuning or performance/alpha claim.

## Macroeconomic vintage audit

A separate [macro data availability and revision audit](MACRO_VINTAGE_AUDIT.md) reconstructs four features from official Philadelphia Fed GDP, unemployment and industrial production vintage archives across 312 monthly signal dates (2000–2025). Comparing the same economic observation periods to later revisions changes the sign of GDP growth in 22 signal months and industrial production growth in 30. The 1,248 retrospective diagnostic rows are kept separate from the historically eligible features. No market-return model is fitted in this module.

### Do the vintage-aware features improve forecasts?

In a separate [frozen exploratory macro-augmentation experiment](MACRO_AUGMENTATION_RESULTS.md), adding four macro features to the original nine-control factor ridge increased MAE by 29.94% and RMSE by 26.43% across the same 830 holdout predictions. The original baseline replicated exactly. The [pre-results protocol](MACRO_AUGMENTATION_PROTOCOL.md) documents fixed choices and paired month-block resampling; the previously seen baseline holdout makes this exploratory rather than independent confirmation. The negative result is retained without tuning it away.

### Temporal extension: 2025–2026

A [separate later-window evaluation](TEMPORAL_EXTENSION_RESULTS.md) tests the old frozen models on 200 industry predictions from Jan 2025–Aug 2026 origins, using the separately pinned CRSP CIZ-based French data vintage. The factor Ridge had the lowest MAE and RMSE among the four full-coverage references. On 170 matched predictions, macro augmentation lowered MAE by 1.75% but increased RMSE by 0.20%; uncertainty intervals crossed zero. Three forecast origins lack an exact three-month unemployment change due to the missing October 2025 survey during the federal appropriations lapse, so the pre-outcome amendment prohibits imputation and discloses the restricted sample. This is a retrospective new-to-project window, not live trading evidence.

## Literature-driven econometric benchmarks

A [matched HAR-inspired and GARCH comparison](HAR_GARCH_RESULTS.md) adds conventional volatility models and variance-specific QLIKE, variance MSE, calibration, and stress diagnostics to the original held-out 830 rows. GARCH had the lowest QLIKE (0.63386 versus factor Ridge 0.68194), but its descriptive paired interval included zero. Five-control Ridge had the lowest MAE, nine-control Ridge had the lowest RMSE and variance MSE. No model dominated, and no tuning was performed on this known holdout. See the [frozen protocol](HAR_GARCH_PROTOCOL.md).

## Portfolio covariance and risk attribution

The [multi-industry covariance study](COVARIANCE_RESULTS.md) combines frozen marginal Ridge forecasts with historical correlations. On 83 previously examined holdout months, it reduced mean covariance Frobenius error by 17.23% and equal-weight portfolio volatility RMSE by 15.24% versus trailing covariance. All 415 forecast/target matrices passed PSD validation. It also tests fixed concentrated and zero-net exposures and demonstrates Euler risk contributions; historical correlations remain unchanged by Ridge scaling. This is exploratory historical risk estimation, not investment performance or optimized allocations.

## At a glance

| Historical demonstration | Result |
|---|---:|
| Daily trading dates | 8,817 (1990–2024) |
| Value-weighted US industry portfolios | 10 |
| Out-of-sample predictions | 2,990 |
| Frozen holdout predictions | 830 (2018–2024) |
| Automated tests | 79 passed |
| Best holdout MAE | 0.067570 (base ridge model) |

The historical experiment is retrospective, using a fixed public archival dataset. A separate synthetic experiment tests the mechanics of publication-date-aware environmental features. The aggregate and synthetic risk experiments do not use individual securities or real environmental disclosures; the separate stock benchmark does use individual security-level volatility characteristics. A third data-engineering pilot links real EPA and SEC source metadata, without training a model.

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

## Three separate research components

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

### 3. Environmental data and issuer identity foundation

A real-data coverage pilot parses EPA GHGRP 2023 direct point-emitter and parent-company spreadsheets, and links six explicitly reviewed public issuer-name candidates to their archived SEC filings. It measures complete ownership allocations across 6,371 of 6,470 valid direct facility records (98.47%). Candidate issuer links cover 150 unique direct facilities, with 157 facility-parent edges. Every linked result is explicitly ineligible for historical modeling pending contemporaneous data-vintage, ownership and identity verification.

A prospective security-level return contract rejects invalid or duplicate observations, missing provenance, ambiguous identifiers and invalid availability timestamps. It cannot establish licensing or historic coverage. No real environmental-feature performance is claimed. [Methods and verified coverage](ENVIRONMENTAL_FOUNDATION.md)

## Reproduce

Use Python 3.12 in a virtual environment. Exact dependencies from the verified run are in requirements-lock.txt. A compatible-version fallback is in requirements.txt.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-lock.txt
    pip install -r requirements-foundation.txt
    OMP_NUM_THREADS=2 python -m pytest -q
    OMP_NUM_THREADS=2 python public_factor_demo.py --download
    OMP_NUM_THREADS=2 python experiment.py --output results_synthetic
    python environmental_foundation.py --download
    python macro_vintage_audit.py --download
    python macro_augmentation_demo.py --download
    python temporal_extension_demo.py --download
    python har_garch_demo.py --download
    python covariance_risk_demo.py --download

On Windows, activate the environment using .venv\Scripts\activate and set the OMP_NUM_THREADS variable through your shell. If the original archives have already been downloaded, omit --download. The script never silently accepts a changed source hash. The verified historical run was repeated from an empty data cache with byte-identical metrics and metadata.

The generated directories remain local and are not tracked by Git:

- public_demo_data/ — downloaded archival inputs.
- results_public_demo/ — historical predictions, fold audit, metrics and run metadata.
- results_synthetic/ — synthetic predictions, fold audit, metrics and run metadata.
- data/environmental_pilot/ — hash-pinned EPA archives.
- results_environmental_pilot/ — source provenance and candidate linkage coverage; not an ESG signal.

## Repository structure

- public_factor_demo.py — archived-data adapter and historical aggregate experiment.
- experiment.py — synthetic environmental-feature research scaffold.
- test_public_factor_demo.py and test_experiment.py — offline unit and regression tests.
- HISTORICAL_RESULTS.md and SYNTHETIC_RESULTS.md — detailed results and reproducibility notes.
- environmental_foundation.py and test_environmental_foundation.py — issuer-linkage pilot and prospective security-return contract.
- ENVIRONMENTAL_FOUNDATION.md — EPA/SEC coverage, source dates, unresolved eligibility, and reproduction.
- macro_vintage_audit.py and test_macro_vintage_audit.py — conservative publication-vintage data reconstruction and tests.
- MACRO_VINTAGE_AUDIT.md — data provenance, revision diagnostics, timing policy and reproduction.
- macro_augmentation_demo.py and test_macro_augmentation_demo.py — matched frozen baseline and macro-augmented comparison.
- MACRO_AUGMENTATION_PROTOCOL.md and MACRO_AUGMENTATION_RESULTS.md — pre-results protocol and negative result.
- temporal_extension_demo.py and test_temporal_extension_demo.py — fixed temporal extension and archive-drift audit.
- TEMPORAL_EXTENSION_PROTOCOL.md, TEMPORAL_EXTENSION_AMENDMENT.md and TEMPORAL_EXTENSION_RESULTS.md — original protocol, documented missing-data amendment, and extension findings.
- har_garch_demo.py and test_har_garch_demo.py — matched HAR-inspired/GARCH benchmark, variance scoring and stress diagnostics.
- HAR_GARCH_PROTOCOL.md and HAR_GARCH_RESULTS.md — literature motivation, fixed protocol and results.
- covariance_risk_demo.py and test_covariance_risk_demo.py — PSD covariance forecasts, fixed exposures, scoring and Euler attribution.
- COVARIANCE_PROTOCOL.md and COVARIANCE_RESULTS.md — method, results, stress and risk decomposition.
- requirements-lock.txt, requirements.txt and requirements-foundation.txt — environment specification.

## Next research steps

1. Extend dependence-aware uncertainty checks to the aggregate industry benchmark and examine per-industry performance without retuning the reported holdout. Evaluate new hypotheses only on genuinely independent future observation windows, without optimizing the known holdout.
2. Verify permitted security-level total-return coverage, point-in-time identifiers, classifications, corporate actions and delistings.
3. Extend the environmental coverage pilot using independently verified historical facility-to-parent-to-issuer mappings and contemporaneous source release timestamps, consistent units and data vintages. Public [EPA GHGRP](https://www.epa.gov/ghgreporting) and [SEC financial statement datasets](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) are candidate sources, not part of the reported experiment.
4. Evaluate the incremental environmental feature on a genuinely independent security-level risk experiment before making any related claims.

This repository is an educational and recruiter-facing research demonstration. It is not financial advice.

