# Pre-outcome extension amendment: missing official observation

Recorded 2026-12-09 after the original protocol's availability validation failed, before computing or inspecting any forecast errors for the new extension. The original strict-completeness protocol remains blocked and unchanged (SHA-256 f8791be9c35fbd184890df032e1044c12fbd4eb1ca4f374fb20d93a95c5811a3).

The RUC26Q1 vintage contains a missing Oct 2025 unemployment observation, which makes the exact 3-month change unavailable at 2026-02-27, 2026-03-31 and 2026-04-30. BLS explicitly reports that the household survey was not collected for October 2025 because federal appropriations lapsed, and the data will not be collected retrospectively. See https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm. No imputation, alternative lag, backfill, or model change is permitted.

All original source, cutoff, fitting, horizon, model, and target decisions remain fixed. Report four non-macro references (trailing63, EWMA, five-control Ridge, nine-control Ridge) over all 20 origins / 200 industry observations. Separately report all five references (including macro) over the complete matched months, with identical rows and original fixed fits; explicitly list excluded origins, counts, reason, and compare baseline on those same rows. The paired macro estimand is conditional on availability (17 origins / 170 rows expected), not the whole window. No replacement outcomes, rolling cutoff or new selection.

The original contiguous six-month bootstrap cannot simply be applied to the gapped selected subset. For the paired descriptive interval, sample six-consecutive-*calendar*-month non-circular blocks from the fixed full 20-month grid using the original seed and 5,000 draws; truncate to 20 sampled calendar months, and compute paired aggregate losses only over available selected months within the draw. No fake observation or loss contribution from any unavailable month. Resampled complete counts may vary; report their range and explicitly note that only 20 calendar months, 17 complete months and a clustered outage make this a weak descriptive interval, not independent confirmatory inference.

Archive overlap and historical replay are unaffected and remain separate diagnostics. The actual extension window has not been scored before this amendment.

