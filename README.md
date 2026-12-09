# Industry Portfolio Risk Forecasting

**An independent quantitative research lab for forecasting equity risk, auditing point-in-time data, and turning marginal forecasts into portfolio covariance and risk attribution.**

The research asks whether transparent statistical and ML models improve next-month volatility forecasts relative to established baselines, which results survive a later evaluation window, and how revisions and dependence affect the interpretation.

![Selected changes in forecast error versus each experiment's reference](docs/selected-results.svg)

> Research demonstration only. The historical data are retrospective archives, not a certified live feed. Results measure forecast error, not alpha, investment performance, or optimal allocations.

## Results at a glance

| Research question | Evidence | Finding |
|---|---|---|
| [Can lagged market features improve industry risk forecasts?](HISTORICAL_RESULTS.md) | 10 industry portfolios; 8,817 daily dates; 830 frozen holdout predictions | Base Ridge reduced MAE 16.1% relative to trailing 63-day volatility. Factor Ridge had the lowest RMSE among original models. |
| [Do extra stock characteristics help?](STOCK_RISK_RESULTS.md) | 819,513 matched stock-months, 15,175 securities | Characteristic Ridge reduced RMSE 14.59%, but increased MAE 1.99% vs persistence. [Uncertainty audit](STOCK_RISK_UNCERTAINTY.md) |
| [Do revised economic data conceal lookahead?](MACRO_VINTAGE_AUDIT.md) | 1,248 historical features across 312 months | Later vintages reversed GDP growth sign in 22 signal months and industrial production growth sign in 30. |
| [Do historically available macro features improve risk forecasts?](MACRO_AUGMENTATION_RESULTS.md) | 830 paired predictions, original frozen holdout | No: MAE +29.94%, RMSE +26.43% versus factor Ridge. |
| [Does that conclusion survive a later window?](TEMPORAL_EXTENSION_RESULTS.md) | 200 full-coverage forecasts; 170 matched macro forecasts, Jan 2025–Aug 2026 origins | Factor Ridge leads the four full-coverage references; macro effect is inconclusive (MAE −1.75%, RMSE +0.20%). |
| [How do traditional econometric models compare?](HAR_GARCH_RESULTS.md) | Six models on 830 identical holdout rows | GARCH lowest QLIKE; five-control Ridge lowest MAE; nine-control Ridge lowest RMSE and variance MSE. |
| [Can better marginal forecasts improve portfolio risk?](COVARIANCE_RESULTS.md) | 83 months, three fixed hypothetical exposures, 415 PSD-validated matrices | Ridge-scaled covariance reduced matrix error 17.23% and equal-weight volatility RMSE 15.24% vs trailing covariance. |
| [Can environmental disclosure data be linked historically?](ENVIRONMENTAL_FOUNDATION.md) | EPA/SEC data-engineering pilot; 6,371 complete facility allocations | Six reviewed issuer candidates; linkage is not yet eligible for a historical ESG model. |

The aggregate and stock targets have different units and populations; percentages compare models only within their own experiments. Reusing the 2018–2024 industry holdout makes the later method studies exploratory. The stock benchmark is conditional on observed next-month volatility, not a certified survivorship-free universe. The 2025–2026 window is previously unexamined for the fixed models, not a prospective live test.

## Research design

```mermaid
flowchart LR
    A[Hash-pinned French archives] --> V[Validate dates, units, missing values]
    B[Philadelphia Fed vintages] --> P[Point-in-time release rules]
    V --> F[Lagged market features]
    P --> F
    F --> T[Purged training / frozen fit]
    T --> H[Matched out-of-sample evaluation]
    H --> R[Variance loss, uncertainty, stress]
    T --> C[Marginal volatility × historical correlation]
    C --> D[PSD covariance / fixed-exposure Euler risk]
    E[Open Source Asset Pricing] --> S[Separate stock-level experiment]
    G[EPA / SEC pilot] --> J[Historical identity eligibility gate]
```

- **Data lineage:** exact source hashes, explicit observation and availability dates, archive-version checks, missing-data diagnostics and no retrospective features in historical model inputs.
- **Temporal discipline:** market inputs end in the preceding calendar month; outcomes are next-month risk; training labels must be completely observed before the fit cutoff. Macro release cutoffs are conservative and strictly precede actual forecast origins. The separate stock study uses exact next-calendar-month security joins and a different archival feature contract.
- **Fair comparisons:** fixed matched rows, train-only scaling and preprocessing, established persistence and econometric references, explicitly frozen exploratory protocols.
- **Model risk:** MAE, RMSE, variance MSE, QLIKE, calibration, cross-industry/time dependence-aware block resampling, stress diagnostics and positive semidefinite covariance validation.
- **Honest results:** negative and mixed findings are preserved, not tuned away. Real environmental signal efficacy remains untested.

## Experiments and methods

| Module | Entry point | Methods / results |
|---|---|---|
| Industry risk | `public_factor_demo.py` | [Historical results](HISTORICAL_RESULTS.md) |
| Stock risk | `stock_risk_demo.py`, `stock_risk_uncertainty.py` | [Results](STOCK_RISK_RESULTS.md) · [Dependence audit](STOCK_RISK_UNCERTAINTY.md) |
| Macro vintage quality | `macro_vintage_audit.py` | [Availability and revision audit](MACRO_VINTAGE_AUDIT.md) |
| Macro augmentation | `macro_augmentation_demo.py` | [Protocol](MACRO_AUGMENTATION_PROTOCOL.md) · [Results](MACRO_AUGMENTATION_RESULTS.md) |
| Later CIZ archive | `temporal_extension_demo.py` | [Protocol](TEMPORAL_EXTENSION_PROTOCOL.md) · [Amendment](TEMPORAL_EXTENSION_AMENDMENT.md) · [Results](TEMPORAL_EXTENSION_RESULTS.md) |
| Econometric benchmarks | `har_garch_demo.py` | [Protocol](HAR_GARCH_PROTOCOL.md) · [Results](HAR_GARCH_RESULTS.md) |
| Portfolio covariance | `covariance_risk_demo.py` | [Protocol](COVARIANCE_PROTOCOL.md) · [Results](COVARIANCE_RESULTS.md) |
| Environmental linkage | `environmental_foundation.py` | [Coverage and eligibility](ENVIRONMENTAL_FOUNDATION.md) |
| Synthetic disclosure mechanics | `experiment.py` | [Synthetic results](SYNTHETIC_RESULTS.md) |

The synthetic experiment uses fabricated returns and delayed disclosures to test code mechanics. It is not empirical ESG evidence.

## Reproduction

Use Python 3.12 in a virtual environment. The dependency files describe the recorded project environment; see individual reports for actual run versions and source-specific requirements. All source downloads are explicit or documented by the corresponding runner. The runners fail closed when required pinned source bytes change.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt -r requirements-foundation.txt
python risk_lab.py
```

The verified [unified reproducibility runner](RISK_LAB_REPRODUCIBILITY.md) passed **87 tests, 10 experiment/audit CLIs, 127 claim checks and 10 source hashes** in a full cached run. It defaults to offline tests, never silently installs dependencies, and verifies selected published results directly from fresh outputs. Windows users can activate with `.venv\Scripts\activate`. The stock study's separate extra dependencies and source retrieval steps are documented in [the uncertainty audit](STOCK_RISK_UNCERTAINTY.md).

For a unified cached run, use `python risk_lab.py --suite core --cache-root . --output results_risk_lab_core`; add `--download` only to explicitly retrieve missing pinned public archives. See [the runner guide](RISK_LAB_REPRODUCIBILITY.md) for environmental, stock and all-suite options.

Individual reproducible experiments (see each report for cache/output options):

```sh
python public_factor_demo.py --download
python macro_vintage_audit.py --download
python macro_augmentation_demo.py --download
python temporal_extension_demo.py --download
python har_garch_demo.py --download
python covariance_risk_demo.py --download
```

Run `experiment.py --output results_synthetic` for the synthetic example; see [environmental foundation](ENVIRONMENTAL_FOUNDATION.md) for its source-specific reproduction. Raw sources, individual forecasts, generated result tables, cache and secrets remain excluded from version control. Individual reports document pinned archive provenance, boundaries, and reproduction limits.

## Data and research references

- [Kenneth French Data Library, December 2024 archive](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library_202412_archive.html) and [current library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). FIZ and CIZ histories are pinned separately; inter-archive changes are measured rather than silently spliced.
- [Chen & Zimmermann, Open Source Cross-Sectional Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection). Pinned CC BY 4.0 source revision; no raw security returns distributed.
- [Philadelphia Fed Real-Time Data Set for Macroeconomists](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history). Separate observation and vintage dates, revised diagnostics only.
- [EPA GHGRP](https://www.epa.gov/ghgreporting) and [SEC financial statement data](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets). Candidate issuer mappings require historical identity and availability validation.
- Corsi (2009), [heterogeneous autoregression](https://doi.org/10.1093/jjfinec/nbp001); Hansen & Lunde (2005), [GARCH benchmark evaluation](https://doi.org/10.1002/jae.800); Patton (2011), [volatility forecast loss functions](https://doi.org/10.1016/j.jeconom.2010.03.034); Ledoit & Wolf (2004), [covariance shrinkage](https://doi.org/10.1016/S0047-259X(03)00096-4); Kilic (2026 revision), [econometric versus machine-learning volatility forecasts](https://www.federalreserve.gov/econres/feds/linear-and-nonlinear-econometric-models-against-machine-learning-models.htm).

## Next research questions

1. Freeze a genuinely prospective evaluation and avoid further optimizing the repeatedly viewed historical holdout.
2. Verify permitted security-level total returns, identifiers, corporate actions, classifications and delistings before expanding to investable-universe analysis.
3. Establish historically available environmental issuer/security mappings and source release timestamps; only then test incremental environmental features on a new held-out sample.
4. Evaluate whether risk estimation gains persist under alternative covariance dynamics and independently specified market stress windows.

The project originated in a sustainability challenge and has evolved into independent educational research. It is not associated with a financial firm and is not financial advice.
