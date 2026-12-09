# Stock-month volatility: dependence-aware uncertainty audit

## Question and scope

Can the previously reported frozen stock benchmark's headline error comparisons survive reasonable alternatives to treating every security-month as independent? The underlying source is the [Open Source Asset Pricing cross-section release](https://huggingface.co/datasets/OpenSourceAP/CrossSection/tree/dd1054254c4501776432caa6d7ce5ecd9586f6a9), by Chen and Zimmermann, pinned to revision dd1054254c4501776432caa6d7ce5ecd9586f6a9. We use only the existing five selected columns (permno, yyyymm, RealizedVol, IdioVol3F and BM). The data license is CC BY 4.0; attribution and the full source implementation caveats remain in the original stock benchmark.

The analysis reconstructs the **same fixed forecasts** in [stock_risk_demo.py](stock_risk_demo.py). It verifies every previously reported sample count, pooled MAE/RMSE, and every target-year MAE/RMSE against the existing reference output (relative numeric tolerance 1e-9, absolute tolerance 1e-12) before estimating uncertainty. There are no new model fits using holdout observations, model choices informed by the holdout, or revised test dates. The reported source's volatility measure is used in its native published units: these are neither returns nor independently certified annualized risk values.

This follow-up protocol was fixed before calculating its additional intervals and regime diagnostics, **after** the original headline results were known. It is a robustness audit of an already examined holdout, not an original preregistered experiment or independent confirmatory test.

## Fixed uncertainty protocol

- Universe: 5,544,521 raw source rows, 1,489,722 training pairs, 819,513 matched holdout pairs across 15,175 PERMNOs. Holdout target months February 2018 through December 2025, exactly 95 contiguous calendar months. Counts per month range from 7,232 to 10,402.
- Matched observations: require both current and next-calendar-month RealizedVol, exactly as the frozen benchmark. 4,907 of 824,420 otherwise eligible holdout origins lack a next-month target (about 0.60%) and are excluded, not treated as zero. This conditioning cannot establish survivorship or delisting-complete coverage.
- Three unchanged forecasts: persistence of current RealizedVol; ridge using RealizedVol; ridge using RealizedVol, IdioVol3F and BM. Same preprocessing, same alpha=1, same strictly pre-January-2018 training-label cutoff, and same nonnegative prediction clipping.
- Paired losses: for every matched target-month observation, calculate each model's absolute and squared error against the identical target. Aggregate counts, absolute-loss sums and squared-loss sums by target-calendar month, which are sufficient statistics for pooled MAE and RMSE. No stock identifiers or individual losses are included in the audit output.
- Primary dependence-aware resampling: **circular moving block bootstrap of six consecutive target-calendar months**, repeated 10,000 times, sampling uniform block start months with replacement. Within each replicate, retain all paired security observations in selected months, preserve contiguous months within blocks, wrap at the end of the sample, and truncate to 95 sampled months. All three models use identical month draws. This retains contemporaneous cross-sectional dependence and adjacent-month variation within blocks without claiming securities or months are independent.
- Fixed sensitivity checks: block lengths of three and twelve months, 10,000 draws each; NumPy generator seed = 20261209 + block length. The six-month result is primary, not selected based on intervals.
- Main estimand weights each security-month observation equally (pooled). An alternative weights each calendar month equally: average monthly MAE and take the square root of average monthly mean squared error (not an arithmetic average of monthly RMSE).
- For each of the three model/comparator pairs and both errors, report absolute difference and relative change. Negative is favorable. Relative change = 100 × (model error / comparator error − 1). Recompute both errors and their difference from the same draws; calculate two-sided 2.5th/97.5th percentile intervals. A zero comparator error makes the relative comparison undefined rather than inventing a rate.
- Describe every target-calendar year and two origin-risk regimes, without subgroup model fitting or subgroup bootstrapping. A high-risk origin month has cross-sectional median observed RealizedVol above the median of the 215 training-origin monthly medians (January 2000–November 2017); the other regime is low-or-equal. The threshold is fixed at 0.01939855 in the source measure's units. Origin medians include observations with no eventual next-month target, to avoid defining regimes using target availability.

Background on dependence-aware block resampling: Künsch (1989), [The Jackknife and the Bootstrap for General Stationary Observations](https://doi.org/10.1214/aos/1176347265), and Politis & Romano (1992), *A Circular Block-Resampling Procedure for Stationary Data* ([author's bibliography](https://mathweb.ucsd.edu/~politis/DPpublication.html)). The assumptions underlying stationary time-series inference are not certified for this market history.

## Primary six-month paired bootstrap

Differences are negative when the first model is better. Absolute differences are in the source volatility measure's native error units. The intervals are unadjusted, conditional, descriptive percentile resampling intervals from the 10,000 paired draws, not formal multi-comparison-adjusted significance tests.

| First model vs comparator | Error | Absolute difference [95% interval] | Relative difference [95% interval] |
|---|---|---:|---:|
| Volatility-only ridge vs persistence | MAE | +0.0008043 [+0.0001589, +0.0012623] | +6.79% [+1.18%, +11.87%] |
| Volatility-only ridge vs persistence | RMSE | −0.0057079 [−0.0069505, −0.0044630] | −14.02% [−15.63%, −12.33%] |
| Characteristics ridge vs persistence | MAE | +0.0002358 [−0.0003684, +0.0006632] | +1.99% [−2.71%, +6.25%] |
| Characteristics ridge vs persistence | RMSE | −0.0059409 [−0.0072215, −0.0046702] | −14.59% [−16.28%, −12.86%] |
| Characteristics ridge vs volatility-only ridge | MAE | −0.0005685 [−0.0006265, −0.0005042] | −4.49% [−5.10%, −3.74%] |
| Characteristics ridge vs volatility-only ridge | RMSE | −0.0002329 [−0.0002773, −0.0001884] | −0.67% [−0.81%, −0.54%] |

The augmented ridge's RMSE improvement versus persistence remains negative throughout the primary resampling interval, but its MAE difference spans both directions. Its point-estimate MAE is worse than persistence. Against the otherwise identical volatility-only ridge, adding IdioVol3F and BM together lowers both MAE and RMSE for the matched sample. This bundled comparison does not identify which input is responsible.

## Block length and weighting sensitivity

Characteristics ridge vs persistence:

| Block (months) | Weighting | MAE change [95% interval] | RMSE change [95% interval] |
|---:|---|---:|---:|
| 3 | Pooled | +1.99% [−2.24%, +5.75%] | −14.59% [−16.89%, −12.33%] |
| 6 (primary) | Pooled | +1.99% [−2.71%, +6.25%] | −14.59% [−16.28%, −12.86%] |
| 12 | Pooled | +1.99% [−3.06%, +6.39%] | −14.59% [−15.82%, −13.12%] |
| 3 | Equal month | +1.69% [−2.91%, +5.88%] | −14.56% [−16.80%, −12.36%] |
| 6 | Equal month | +1.69% [−3.36%, +6.42%] | −14.56% [−16.19%, −12.86%] |
| 12 | Equal month | +1.69% [−3.65%, +6.50%] | −14.56% [−15.76%, −13.13%] |

All specified block and weighting combinations preserve the mixed conclusion (lower RMSE, ambiguous MAE improvement versus persistence). The incremental characteristics-ridge comparison versus volatility-only ridge has negative MAE and RMSE intervals in all six combinations. Volatility-only ridge versus persistence has an adverse pooled MAE interval across all three block lengths; the equal-month 12-month sensitivity narrowly includes zero. All results for all contrasts, weighting choices, absolute and relative comparisons are emitted to the local aggregate audit JSON.

## Year and regime stability (descriptive)

Relative errors of characteristics ridge versus persistence, using pooled weighting within each group:

| Target calendar year | Months | Matched security-months | MAE change | RMSE change |
|---|---:|---:|---:|---:|
| 2018 (Feb–Dec) | 11 | 80,647 | +5.60% | −15.09% |
| 2019 | 12 | 89,691 | +11.65% | −12.87% |
| 2020 | 12 | 90,813 | −12.51% | −13.84% |
| 2021 | 12 | 101,502 | +6.25% | −16.08% |
| 2022 | 12 | 112,876 | +4.29% | −10.25% |
| 2023 | 12 | 111,715 | +6.03% | −15.82% |
| 2024 | 12 | 112,734 | +5.18% | −12.88% |
| 2025 | 12 | 119,535 | +0.68% | −16.02% |

RMSE is lower in every reported year; MAE is lower in 2020 only. This is a descriptive pattern across the existing holdout, not evidence for a new regime-conditioned decision rule.

| Origin-risk regime | Target months | Matched security-months | MAE change | RMSE change |
|---|---:|---:|---:|---:|
| High (above training median threshold) | 26 | 218,313 | −4.70% | −13.57% |
| Low or equal | 69 | 601,200 | +5.24% | −14.91% |

Both regime slices show lower RMSE, with opposite signs for MAE. The high-regime threshold was derived from training-origin information only, and no regime predictor is trained. The subgroup sample sizes, selection, serial dependence, and shared market exposures preclude reliable independent-inference claims here. Do not use these results to choose a switch rule against this same holdout.

## Reproduce

The audit uses the original frozen benchmark source revision and exactly the same five-column cache. Use the previously documented Python 3.12 environment and stock research dependencies; verified versions include NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1, PyArrow 26.0.1, huggingface-hub 2.6.0 and fsspec 2026.9.0.

    mkdir -p results_stock_uncertainty
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python stock_risk_demo.py --cache data/stock-selected.parquet --output results_stock_uncertainty/reference.json
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python stock_risk_uncertainty.py --cache data/stock-selected.parquet --reference results_stock_uncertainty/reference.json --output results_stock_uncertainty/uncertainty.json
    OMP_NUM_THREADS=2 python -m pytest -q

If the selected cache already exists, the first command reuses it. The audit requires the original reference output and stops at mismatching counts or error metrics, including any per-year mismatch. In the verification run it independently reproduced all published benchmarks before calculating bootstrap intervals. It records hashes of the actual local input cache and reference JSON; a differently serialized but equivalent cache can have a different byte hash. No source rows, security identifiers, or result files are included in the repository. The output JSON contains protocol, reference verification, aggregate comparison intervals, counts, threshold and all year/regime comparisons.

The 46 local tests passed including eight new tests for deterministic circular contiguous blocks, pooled versus equal-month weighting, paired resampling math, exact calendar-month validation, frozen reference reconstruction, feature/target timing and undefined relative denominators.

## Interpretation and unresolved limitations

This bootstrap conditions on the **already-fitted** models and the particular matched holdout. It does not include training-fit uncertainty or arbitrary long-memory dependence. Circular blocks add an artificial adjacency between the last and first sample months; the 95-month sample has few effectively distinct long blocks. Stationarity and exchangeability of blocks during changing market conditions are unverified; these descriptive intervals are not statistical guarantees.

The compiled public characteristics archive is a retrospective revision, not certified contemporaneous releases of all features or a verified complete investment universe. Missing targets remain excluded, and native risk definitions have not been recreated from licensed daily security returns. Neither the aggregate industry-risk study nor the separate EPA/SEC issuer linkage certifies an environmental signal for these securities. There are no ESG features in the stock benchmark. The work measures empirical prediction errors only; it makes no claims of alpha, trading profits, portfolio sizing outcomes, statistical significance, live performance or investment advice.

