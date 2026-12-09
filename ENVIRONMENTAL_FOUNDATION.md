# Environmental data and issuer identity foundation

This is a **data coverage and identity-linkage pilot**, not a stock return experiment. It establishes reproducible source provenance, facility-level join rules, candidate public issuer links and a gate for future security-level inputs. No stock price data, ESG signal, corporate carbon score, trading strategy or performance claim is produced.

## Sources and time provenance

The U.S. Environmental Protection Agency's **Greenhouse Gas Reporting Program (GHGRP)** is the source of the emissions and reported parent-company data.

| Source | Selected data | Provenance |
|---|---|---|
| [EPA GHGRP data sets](https://www.epa.gov/ghgreporting/data-sets) | 2023 summary ZIP, member ghgp_data_2023.xlsx, sheet Direct Point Emitters | Workbook reports data as of August 16, 2024; units metric tonnes CO2 equivalent, IPCC AR4 GWP. Publisher file modification date observed as October 15, 2024. |
| [EPA reported parent companies](https://www.epa.gov/ghgreporting/data-sets) | Binary workbook ghgp_data_parent_company.xlsb, sheet 2023 | Parent-company name and ownership percentage for GHGRP reporting year 2023. Publisher file modification date observed as October 11, 2024. |
| [EPA announcement](https://www.epa.gov/newsreleases/epa-releases-2023-data-collected-under-greenhouse-gas-reporting-program) | Reporting year 2023 public data release | October 14, 2024 |
| [SEC EDGAR filings](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) | Six FY2023 Form 10-K filing-index records | Filer name, CIK, accession, report period, acceptance date/time; manually transcribed and verified against the linked official index pages on December 9, 2026. |

The two EPA source files were retrieved and pinned by SHA-256 on December 9, 2026. The script verifies the original published URLs and archive hashes before reading. The exact files are external and not redistributed. Source URLs, hashes and coverage are also emitted in the local provenance output.

**Do not turn the 2023 reporting period into a 2023 feature date.** The public data release was announced October 14, 2024; using the later observed file date gives a conservative source-date floor of October 15, 2024. That is **not a verified first-publication timestamp of these exact bytes**, nor evidence that all historical names and ownership links were established by that date. The snapshots may incorporate revisions. No historical signal may consume the candidate outputs: actual_first_availability_confirmed and historical_join_eligible are both false. A future point-in-time pipeline needs verified archived release vintages, entity-link knowledge dates, and strictly subsequent signal timestamps.

Direct SEC data downloads from the verification environment returned HTTP 403. No automated retry or workaround was used. The official EDGAR archived filing-index pages were instead read via public web lookup, and the six factual records are embedded as a small, inspectable registry. This is a manually sourced fixture of real SEC metadata, **not an automated EDGAR ingestion implementation**.

## Facility-level coverage and QA

The unit of linkage is the EPA facility ID for the **Direct Point Emitters** sheet, not a ticker, address, facility name or SEC filer ID. Only the source fields required for this limited coverage study are parsed. The script uses data-only spreadsheet readers and does not launch Excel or execute workbook macros.

1. Validate reporting year, units and workbook headers. Reject invalid/nonpositive facility IDs, non-finite or negative emissions, and all duplicated facility IDs (not silently deduplicate).
2. Use the 2023 ownership sheet. Require every reported parent assignment for a facility to have a nonempty name, positive ownership percentage at most 100, no duplicate normalized parent name, and the shares to sum to 100 within 0.01 percentage points. Exclude the entire facility allocation when a requirement fails. Do not guess missing owners or rescale percentages.
3. Join validated rows by facility ID (many ownership rows to one direct-emissions row). Multiply each facility's direct emissions by its reported ownership share. Reconcile the sum across eligible parents to the source total within the stated rounding budget.
4. Candidate issuer linkage uses only case, whitespace and trailing punctuation normalization. Match a reported parent name to the manually verified SEC filer name; do not fuzzy-match or infer parent/subsidiary relationships. A match is a candidate, not independently certified legal-entity identity.

| Coverage measure | Verified count |
|---|---:|
| Valid unique direct point-emitter facility rows | 6,470 |
| Ownership source rows | 9,060 |
| Distinct facilities in ownership workbook | 8,106 |
| Ownership facilities meeting validation gate | 7,993 |
| Direct facilities with any reported parent | 6,470 |
| Direct facilities with fully eligible ownership allocation | 6,371 (98.47%) |
| Direct facilities excluded by ownership gate | 99 |
| Six selected issuer candidates: unique linked direct facilities | 150 |
| Facility-parent candidate edges (joint owners can share a facility) | 157 |
| Historically eligible model rows | **0** |

The ownership validation flags 100 facilities with invalid assignments, 98 with totals outside the tolerance, and 6 with duplicate normalized names across the full parent workbook. These categories can overlap. Valid direct-emitter source rows contain 2.38284 billion metric tonnes CO2e; included eligible facilities account for 2.32060 billion. The ownership-weighted sum differs from that included total by about 54 tonnes due to permitted source precision/rounding; this is not a national GHGRP total.

## Small SEC issuer linkage cohort

Six recognizable reported names were deliberately selected for a coverage exercise, not sampled randomly or selected using performance. Filer CIKs are taken from each official index, rather than inferred from the accession prefix (the prefix can identify a filing agent). Duke and Dow have multi-registrant filings; the named parent CIK is selected explicitly.

| SEC issuer candidate | CIK | FY2023 10-K accepted (as displayed by SEC) | Named reporting facilities | Direct facilities before ownership gate | Eligible direct facilities |
|---|---|---|---:|---:|---:|
| [Exxon Mobil Corp](https://www.sec.gov/Archives/edgar/data/34088/000003408824000018/0000034088-24-000018-index.htm) | 0000034088 | 2024-02-28 16:37:18 | 68 | 35 | 34 |
| [Chevron Corp](https://www.sec.gov/Archives/edgar/data/93410/000009341024000013/0000093410-24-000013-index.htm) | 0000093410 | 2024-02-26 16:07:14 | 53 | 31 | 31 |
| [Duke Energy Corp](https://www.sec.gov/Archives/edgar/data/1326160/000132616024000037/0001326160-24-000037-index.htm) | 0001326160 | 2024-02-23 13:27:16 | 49 | 40 | 40 |
| [Nucor Corp](https://www.sec.gov/Archives/edgar/data/73309/000095017024021195/0000950170-24-021195-index.htm) | 0000073309 | 2024-02-27 16:21:09 | 26 | 26 | 26 |
| [Dow Inc.](https://www.sec.gov/Archives/edgar/data/1751788/000175178824000010/0001751788-24-000010-index.htm) | 0001751788 | 2024-01-31 07:45:34 | 16 | 16 | 15 |
| [Steel Dynamics Inc](https://www.sec.gov/Archives/edgar/data/1022671/000155837024002152/0001558370-24-002152-index.htm) | 0001022671 | 2024-02-29 13:35:31 | 11 | 11 | 11 |

These names and counts are coverage diagnostics, not a company ranking. Unknown data is not interpreted as zero; a zero reported emissions value is distinct from an unavailable estimate. The candidate output explicitly labels the metric as covered-name ownership-share emissions, not corporate carbon emissions.

EPA's GHGRP covers certain facilities/suppliers and emissions types, not all emissions across a company's operations, and its reported parent is a U.S. parent. This pilot excludes the other worksheets (oil and gas aggregation categories, suppliers, transmission, injection, etc.) to avoid mixing potentially overlapping definitions and scope categories. There is no attribution to all affiliates, historical acquisitions, foreign operations, other greenhouse-gas scopes, corporate revenue, or financial consolidated reporting. Neither an emissions intensity score nor a claim of comprehensive corporate coverage is warranted.

## Future security-level return data contract

No licensed or otherwise permitted, survivorship-aware security-level return source was verified for this experiment. A public price chart alone is insufficient: it may omit defunct listings and delisting returns, provide undocumented adjustments/revisions, or be subject to usage restrictions. SEC filings provide issuer information, not a market total-return history. CIK identifies a filing entity, not a listed security.

Only after obtaining a documented and permitted dataset should a separate source manifest and file be validated:

| Required CSV field | Meaning |
|---|---|
| security_id | Stable security-level ID in the declared source namespace, not ticker or CIK |
| issuer_cik | 10-digit zero-padded historical issuer CIK |
| trade_date | YYYY-MM-DD US trading date |
| total_return | Decimal daily total return, including documented corporate action treatment |
| currency | USD for this research contract |
| listing_status | active, or delisted on its terminal observation |
| return_available_at | ISO timestamp with explicit offset for source observation availability |
| source_record_id | Traceable original return record |
| source_vintage_id | Source's documented vintage |

The companion JSON manifest requires nonempty declarations for source_url, retrieved_at_utc (explicit UTC timestamp), license_reference, redistribution_policy, coverage_definition, historical_universe_definition, corporate_action_method, delisting_return_treatment, security_id_namespace, issuer_link_method, availability_timestamp_method and source_vintage_definition.

Structural checks reject missing fields or declarations, invalid/duplicate security/date rows, substitute CIKs, malformed date/timestamp values, impossible returns below -100%, unknown listing states, currency mismatch, availability before the trading date or after retrieval, and observations after a recorded delisting. A passing structural result is **not permission verification, coverage certification, point-in-time certification or eligibility to train**; the output always sets model_eligible to false pending human source review. A future research run will independently verify actual date completeness, historical universe construction, delistings, security/issuer links and exact data availability. Multiple listed securities may share a CIK.

## Reproduce

Use a Python 3.12 virtual environment and the pinned packages from the project root:

    pip install -r requirements-lock.txt
    pip install -r requirements-foundation.txt
    OMP_NUM_THREADS=2 python -m pytest -q
    python environmental_foundation.py --download

The verified archives are cached in data/environmental_pilot/. The local generated issuer_candidates.csv and coverage_and_provenance.json are written to results_environmental_pilot/. These locations and raw data file types are ignored by Git. The output is intended for inspection, not redistribution as an issuer-level ESG dataset. Running with an empty cache redownloads the same two official files; a changed hash causes a hard failure. If the official files are no longer unchanged, record a new vintage and re-evaluate the assumptions instead of silently updating the pin.

Once a permitted return file and its manifest are available, validate only its structural contract:

    python environmental_foundation.py --validate-returns data/returns.csv --return-manifest data/manifest.json

The validator does not produce a backtest or train a model. Current tests use fabricated fixtures for invalid records, ownership disqualification, exact-name join semantics, missing-versus-zero behavior, stable identifier and vintage requirements, duplicate/date and terminal delisting errors. Tests are offline; the real EPA pilot was run separately using the source archives.

Before later security-level modeling: verify an independently reviewed historical parent-to-issuer crosswalk, a security-level return source under appropriate terms, contemporaneous availability and mapping dates, and correct corporate boundaries and intensity denominator. The current historical aggregate-volatility measurements in HISTORICAL_RESULTS.md remain unrelated to these candidate environmental disclosures.

