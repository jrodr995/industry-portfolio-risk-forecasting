# Reproduce and validate the risk research lab

The lab brings the individual documented experiments under one reproducibility entry point without changing any model or historical result. It is a local research verification tool, not a package installer, hosted service, data mirror or trading system.

## Quick offline start

Create a Python 3.12 virtual environment and install the documented pinned dependencies yourself (installation is a separate, explicit network operation):

```sh
python -m venv .venv
# activate the environment for your platform
python -m pip install -r requirements-lock.txt -r requirements-foundation.txt
python risk_lab.py
```

With no arguments, the runner executes the full local synthetic/unit-test fixture suite only; it does not invoke any data download or empirical experiment. It disables pytest's on-disk cache and uses deterministic two-thread numerical-library settings. Tests do not require the public datasets. This is not an operating-system network sandbox.

The preflight checks installed distribution metadata for every lockfile pin, the imported runtime version of core scientific libraries, and Python 3.12. It reports expected and actual versions and rejects mismatches by default; required missing libraries must be installed manually. Use `--allow-version-drift` only deliberately if reproducing on a different pinned environment; numerical claim checks still apply. Byte-identical outputs between different package versions, processors or operating systems are not promised.

## Run the core historical research

```sh
python risk_lab.py --suite core --cache-root . --output results_risk_lab_core
```

The cache root is the parent containing these directories. The core suite requires the original two December 2024 FIZ archives in `public_demo_data/`, three pinned Philadelphia Fed XLSX sources in `data/macro_vintages/`, and the two pinned October 2026 CIZ archives in `data/temporal_extension/`. To explicitly allow retrieval of missing pinned public files:

```sh
python risk_lab.py --suite core --download --output results_risk_lab_download
```

A provider may have replaced a current snapshot; if downloaded bytes do not match the original hash, the relevant original CLI fails closed. Existing files with mismatched hashes are never accepted or silently replaced. Exact reproduction then requires the preserved pinned source archive. Source usage and redistribution restrictions are described in the individual research reports.

The core suite runs the original CLI commands, independently, in this order:

1. Synthetic pipeline smoke experiment (hardcoded seed 42).
2. Historical aggregate FIZ factor-risk forecasting.
3. Vintage-aware macro availability and revision audit.
4. Fixed macro augmentation comparison.
5. FIZ-trained temporal extension on the CIZ archive, including its documented missingness amendment.
6. HAR-inspired and GARCH econometric forecasts with variance losses.
7. Fixed multi-industry covariance and illustrative portfolio risk.

All preserve the original data dates and holdout boundaries; no parameter changes or new result-driven model selection.

## Optional empirical modules

```sh
python risk_lab.py --suite environmental --cache-root . --output results_risk_lab_epa
```

Add `--download` only if explicitly retrieving the two pinned EPA workbooks. The environmental linkage audit remains a coverage research pilot, not an audited investable historical signal. No external SEC request is made by the runner.

Stock benchmark and uncertainty audit require a pre-existing **exact** selected five-column Parquet cache. Optional dependencies (install manually): pyarrow==26.0.1, huggingface-hub==2.6.0, fsspec==2026.9.0. To use the same current local selected cache:

```sh
python risk_lab.py --suite stock --stock-cache data/stock-selected.parquet --output results_risk_lab_stock
```

Source release and caveats are documented in the stock research reports. The runner verifies the selected cache SHA-256 f2192cf0d8bf22e4cb199abd9106fa2cc347eafec02a2a56db496d520222d1e9 and will never request the source automatically, even if `--download` is set. A differently serialized cache might contain equivalent rows but is not accepted by this strict wrapper; the individual original stock CLI can be used independently according to its documentation. The wrapper does not publish the cache. A complete reproduction of all modules is available via `--suite all` with an explicit existing stock cache.

## Validation and output provenance

The runner:

- Prevents overwrite: each invocation requires a new output directory; omitted paths get a timestamped ignored results directory. In the repository, output must begin with the existing ignored `results` prefix.
- Verifies source archive SHA-256 before use (or marks explicitly allowed missing public sources for download) and again after completion. The original CLIs independently enforce the same source pins. Optional stock never retrieves implicitly.
- Invokes each exact original CLI using the current interpreter, isolated output subdirectory, and fixed thread environment. No package installation or silent source-version refresh.
- Checks the expected output filename allowlist and hashes each generated artifact. Validates sample counts, timing/missingness invariants and selected published numerical claims directly from fresh CSV/JSON, not from the README or previous run output. Counts and status strings must match exactly. Numerical claims use absolute tolerance 5e-6 and relative tolerance 1e-6 (full precision or the stated report precision), with absolute tolerance 1e-12 for expected zero reconstruction differences; this is a reproducibility check, not a statistical confidence interval.
- Writes `risk_lab_summary.json` with status, UTC times, preflight versions, source hash statuses, runner and lockfile hashes, script/output hashes and sizes, successful steps and individual checked numerical expectations. It does not include private machine paths, environment variable contents, raw subprocess logs, source rows or prediction records. Failure returns nonzero and records a sanitized reason; use the specific original CLI if local debugging is needed.

Raw inputs and generated artifacts remain local and ignored. The published claims verified by the wrapper remain appropriately scoped: synthetic pipeline checks, aggregate historical risk forecasts, retrospective stock-month characteristic benchmarks, macro vintage/availability comparisons and environmental identifier coverage, not live trading evidence. The wrapper is an implementation-level verification aid, not an independent reproduction of source publisher methods or an assurance of real-time point-in-time data availability.


## Verified complete local run

On 2026-12-09, the final runner's `--suite all` completed using existing pinned caches, without downloads: **87 unit tests, ten experiment/audit CLIs, 127 numerical and categorical claim checks, ten verified source hashes**. Runtime about 141 seconds in the verification environment, not a speed guarantee. Python 3.12.3; imported and distribution versions matched all required pins, including scikit-learn 1.9.1. The earlier temporal-extension run had recorded an imported scikit-learn runtime of 1.9.0; the final locked 1.9.1 run validated its reported numerical results within tolerance. The prior environment's byte identity does not imply cross-version identity. The local summary records the actual version and both lockfile hashes; it is not necessary to publish machine-specific output files.

