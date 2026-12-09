# Historical macro feature availability and revision audit

Independent educational research module. The goal is to distinguish economic information reconstructed from historically available publisher snapshots from the values visible today. This is a data-engineering and research-design audit, not a model, prediction, trading strategy, investment recommendation, or demonstration of alpha.

## Data and provenance

The Federal Reserve Bank of Philadelphia's [Real-Time Data Set for Macroeconomists (RTDSM)](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists) supplies dated snapshots of the historical time series rather than only today's revised history. Its [full-series catalog](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history) states updates occur at month end. Cite Croushore & Stark (2001), *A Real-Time Data Set for Macroeconomists*, Journal of Econometrics 105, 111–130. See the publisher's [website terms](https://www.philadelphiafed.org/about-us/privacy-notice); use is educational and research-oriented. No publisher workbook or raw data is redistributed, and no affiliation or endorsement is implied.

Official XLSX files retrieved 2026-12-09. The code pins exact bytes (SHA-256), worksheet and documented source label structure:

| Series (publisher page) | Observation / vintage frequency | Observation rows | Vintage columns | File / SHA-256 |
|---|---|---:|---:|---|
| [RUC, civilian unemployment rate](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/ruc) | Monthly / quarterly | 958 | 245 | rucQvMd.xlsx / 6d71ed02af7c0615104702115554c99f52e470a022c461b6acb56d5c8c5c4072 |
| [ROUTPUT, real aggregate output](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/routput) | Quarterly / monthly | 319 | 734 | routputMvQd.xlsx / 0e56c98420f66bb9b317665fe64d7fcbacf93dc2fa770c9e17ab491f57a1757f |
| [IPT, total industrial production](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/ipt) | Monthly / monthly | 1,294 | 769 | iptMvMd.xlsx / 8bb59c9c1632fe78f2c6910abe38295adba288ae6f7e0f074189c3da8996eaa4 |

Rows include missing observations and padding; counts do not represent continuous nonmissing coverage. Monthly releases are not annual vintage aggregates. The [RUC specific documentation](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/RUC/specific_documentation_RUC.pdf?hash=6BE5193C1647B3EDF9DBF9D719144461&sc_lang=en) defines February 15, May 15, August 15 and November 15 snapshots. The [industrial-production documentation](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/documentation/doc_ip.pdf?hash=B851C9111E3C8332A9C33A733292EDF2&sc_lang=en) explains that the vintage day varies with the release date, and the index reference base can change. GDP annualized growth likewise uses levels within a single vintage; it is a derived measure, not an exact copy of published headline growth in all cases.

## Frozen protocol

- One observation of each feature at each calendar month end from Jan 2000 through Dec 2025: 312 signal dates, chosen to align the endpoint with the existing stock-risk benchmark, not to optimize results.
- RUC snapshot availability is the documented quarterly vintage date. For GDP and IP, month-end is the deliberately conservative availability date. Eligibility requires that availability is **strictly before** the signal date, even on month end. Thus those monthly features use at most the preceding month's snapshot. No trading-hour timing is certified.
- Select the latest eligible **single vintage** and its latest nonmissing observation. The source schema must be contiguous, unique, finite and plausible; reject numeric observations ending later than their vintage availability. Missing data is explicit; do not mix vintages, impute, or search older vintages for missing lags.
- Features: unemployment rate (percentage points); unemployment change over exactly 3 calendar months (percentage points); GDP real annualized quarter-over-quarter growth, 100 × [(Y_t / Y_t−1)^4 − 1]; industrial production year-over-year growth, 100 × [(I_t / I_t−12) − 1]. All numerator/denominator cells come from the same vintage.
- Retrospective diagnostics compare the same observation period and exact lag in the latest vintage eligible strictly before 2026-12-09. That is RUC26Q4 (Nov 15), ROUTPUT26M11 and IPT26M11 (Nov 30 under the policy). The GDP workbook contains a Dec 2026 vintage column, which is excluded. Later snapshots are **not** historical model features; they never enter the as-of CSV.
- Do not treat calendar month-ends as market trading times. This is a reconstructed publisher vintage archive, not an independent certification of when every release was available. RUC quarterly snapshots are intentionally coarse compared with monthly BLS releases; values may repeat across signals.

## Results from the pinned workbooks

All 1,248 as-of feature rows are available and all 1,248 corresponding retrospective comparisons are computable. The actual economic information can be quite different from the retrospective values. Differences are later-vintage minus as-of, in percentage points for each feature.

| Feature | Available / comparable | Changed signal months (absolute difference > 1e−9) | Mean absolute revision (pp) | Median absolute revision (pp) | Max absolute revision (pp) | Opposite nonzero sign counts |
|---|---:|---:|---:|---:|---:|---:|
| Unemployment level | 312 / 312 | 159 | 0.055 | 0.100 | 0.200 | 0 |
| Unemployment 3-month change | 312 / 312 | 215 | 0.094 | 0.100 | 0.400 | 6 |
| Real GDP annualized q/q growth | 312 / 312 | 312 | 1.121 | 0.973 | 4.928 | 22 |
| Industrial production y/y growth | 312 / 312 | 312 | 1.185 | 0.992 | 3.894 | 30 |

Observation age spans 28–122 days for RUC, 90–215 for GDP, and 59–122 for IP. Vintage age spans 13–77 days for RUC and 28–31 days for GDP/IP. Unique economic observation periods are 105 (RUC), 104 (GDP) and 310 (IP). These counts are per **signal month**, not independent release observations or statistical estimates of prediction error. Revisions may include historical changes in methodology and seasonal adjustment. Results describe differences in these snapshots, not consequences for equity performance. No stock returns or environmental records are joined in this module; no model is fitted.

## Reproduction

From the repository root in a fresh virtual environment, install the existing pinned project dependencies and run:

```sh
python -m pip install -r requirements-lock.txt -r requirements-foundation.txt
python macro_vintage_audit.py --download --data-dir data/macro_vintages --output results_macro_vintages
python -m pytest -q test_macro_vintage_audit.py
```

The official workbook URLs and hashes are specified in the code. The script refuses changed hashes, undocumented schemas or unknown values rather than silently rolling forward the source. If the publisher replaces the snapshots, exact reproduction requires a locally preserved copy matching the recorded hash; a new version must explicitly document dates and hashes. The pinned inputs and outputs are deliberately excluded from version control.

Output files (separate by purpose):

- `asof_features.csv`: eligible historical feature rows, source vintage, availability, observation period/lag, value/status and age.
- `revision_diagnostics_only.csv`: retrospective same-period comparisons, explicitly flagged for audit only. Never use as modeling features.
- `macro_provenance.json`: pin metadata, coverage, eligibility policy, limitations and aggregate comparison metrics.

Synthetic unit tests verify date boundaries, leap day and year rollover, exact-lag and same-vintage growth, future-vintage mutation invariance, malformed and future observation rejection, hash failure and output separation. They do not claim validation of independent release timestamps.

