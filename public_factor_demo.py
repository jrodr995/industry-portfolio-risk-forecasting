"""Historical aggregate risk demo. Not a live backtest, ESG study, or trading strategy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVE = "https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/ftp_202412/"
SOURCES = {
    "industry": (
        "10_Industry_Portfolios_daily_CSV.zip",
        "e2c3cb591feb794a2d22930dab5f487ea5f5c51ede7dd7a5703ada022ae8b36a",
    ),
    "factors": (
        "F-F_Research_Data_Factors_daily_CSV.zip",
        "2ea687afb4b1b8f75c67bcb8b414a6bc5510e42d36b8671335b0fced2ae3b985",
    ),
}
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "HiTec", "Telcm", "Shops", "Hlth", "Utils", "Other"]
FACTORS = ["Mkt-RF", "SMB", "HML", "RF"]
BASE = ["vol21", "vol63", "mean63", "abs21", "ewma"]
EXTRA = ["market_vol63", "smb_vol63", "hml_vol63", "market_beta63"]
MODELS = ["trailing63", "ewma", "ridge_base", "ridge_factors"]
START = "1990-01-01"
END = "2024-12-31"
HOLDOUT = "2018-01-01"
ANN = np.sqrt(252)


def verified_archive(key: str, directory: Path, download: bool = False) -> bytes:
    name, expected = SOURCES[key]
    path = directory / name
    if path.exists():
        payload = path.read_bytes()
    elif download:
        # Only the explicitly selected public archival URLs; no redirects to other domains.
        request = urllib.request.Request(ARCHIVE + name, headers={"User-Agent": "Public-Research-Demo/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.geturl() != ARCHIVE + name:
                raise ValueError("unexpected source URL")
            payload = response.read(20_000_001)
    else:
        raise FileNotFoundError(f"{name} missing; use --download")
    if len(payload) > 20_000_000 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{name}: unexpected archive content; inspect source rather than silently replacing")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        members = z.infolist()
        if len(members) != 1 or not members[0].filename.lower().endswith(".csv") or members[0].file_size > 20_000_000:
            raise ValueError("unexpected CSV archive contents")
        return z.read(members[0])


def parse_daily(raw: bytes, key: str) -> pd.DataFrame:
    """Parse only the expected daily table; never mix equal- with value-weighted industry rows."""
    expected = INDUSTRIES if key == "industry" else FACTORS
    lines = raw.decode("utf-8-sig").splitlines()
    if not any("202412 CRSP database" in line for line in lines[:10]):
        raise ValueError("unexpected archive vintage")
    if key == "industry":
        starts = [i for i, line in enumerate(lines) if line.strip() == "Average Value Weighted Returns -- Daily"]
        if len(starts) != 1:
            raise ValueError("value-weighted section missing or ambiguous")
        lines = lines[starts[0] + 1:]
    header = [i for i, line in enumerate(lines) if [v.strip() for v in next(csv.reader([line]))] == ["", *expected]]
    if not header:
        raise ValueError("unexpected header")
    rows = []
    for line in lines[header[0] + 1:]:
        fields = [v.strip() for v in next(csv.reader([line]))]
        if not fields or not re.fullmatch(r"\d{8}", fields[0]):
            break
        if len(fields) != len(expected) + 1:
            raise ValueError("malformed daily row")
        rows.append(fields)
    if not rows:
        raise ValueError("empty daily table")
    table = pd.DataFrame(rows, columns=["date", *expected]).set_index("date")
    table.index = pd.to_datetime(table.index, format="%Y%m%d", errors="raise")
    if table.index.has_duplicates or not table.index.is_monotonic_increasing:
        raise ValueError("duplicate or unordered dates")
    table = table.apply(pd.to_numeric, errors="raise").replace([-99.99, -999.0], np.nan) / 100.0
    return table


def validate_sample(industry: pd.DataFrame, factors: pd.DataFrame, start=START, end=END):
    industry = industry.loc[start:end].copy()
    factors = factors.loc[start:end].copy()
    if not industry.index.equals(factors.index):
        raise ValueError("industry and factor daily dates differ")
    if industry.empty or industry.index[-1] != pd.Timestamp(end):
        raise ValueError("incomplete requested end date")
    if industry.index[0].to_period("M") != pd.Timestamp(start).to_period("M"):
        raise ValueError("incomplete requested start month")
    expected_months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    counts = industry.groupby(industry.index.to_period("M")).size()
    if not counts.index.equals(expected_months) or counts.min() < 15:
        raise ValueError("missing or implausibly sparse monthly coverage")
    if not np.isfinite(industry).all().all() or not np.isfinite(factors).all().all():
        raise ValueError("missing or invalid sample observation")
    if (industry < -1).any().any():
        raise ValueError("invalid total return")
    return industry, factors


def build_aggregate_panel(industry: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    # All source dates aligned and complete in selected sample. Use actual trading dates.
    if not industry.index.equals(factors.index) or not industry.index.is_monotonic_increasing:
        raise ValueError("misaligned source calendars")
    market = factors["Mkt-RF"] + factors["RF"]
    common = pd.DataFrame(index=industry.index)
    common["market_vol63"] = market.rolling(63, min_periods=63).std(ddof=0) * ANN
    common["smb_vol63"] = factors["SMB"].rolling(63, min_periods=63).std(ddof=0) * ANN
    common["hml_vol63"] = factors["HML"].rolling(63, min_periods=63).std(ddof=0) * ANN
    periods = industry.index.to_period("M")
    month_ends = pd.Series(industry.index, index=periods).groupby(level=0).max()
    rows = []
    for asset in industry.columns:
        ret = industry[asset]
        f = common.copy()
        f["vol21"] = ret.rolling(21, min_periods=21).std(ddof=0) * ANN
        f["vol63"] = ret.rolling(63, min_periods=63).std(ddof=0) * ANN
        f["mean63"] = ret.rolling(63, min_periods=63).mean()
        f["abs21"] = ret.abs().rolling(21, min_periods=21).mean()
        # Zero-mean exponentially weighted variance, lambda 0.94, fixed before holdout.
        f["ewma"] = np.sqrt(ret.pow(2).ewm(alpha=0.06, adjust=False, min_periods=63).mean()) * ANN
        f["market_beta63"] = ret.rolling(63, min_periods=63).cov(market) / market.rolling(63, min_periods=63).var()
        for month in month_ends.index[1:-1]:
            feature_end = month_ends[month - 1]  # intentionally one calendar month behind signal
            signal_date = month_ends[month]
            following = ret[periods == month + 1]
            values = f.loc[feature_end, BASE + EXTRA]
            if len(following) < 15 or not np.isfinite(values).all():
                continue
            rows.append({
                "asset": asset, "signal_month": str(month), "feature_end": feature_end,
                "signal_date": signal_date, "target_start": following.index[0],
                "target_end": following.index[-1], "target_count": len(following),
                "target_vol": following.std(ddof=0) * ANN, **values.to_dict(),
            })
    panel = pd.DataFrame(rows).sort_values(["signal_date", "asset"]).reset_index(drop=True)
    if panel.empty or panel.duplicated(["asset", "signal_date"]).any():
        raise ValueError("empty or duplicate panel")
    if not ((panel.feature_end < panel.signal_date) & (panel.signal_date < panel.target_start) & (panel.target_start <= panel.target_end)).all():
        raise ValueError("invalid feature/label chronology")
    return panel


def evaluate_aggregate(panel: pd.DataFrame, holdout=HOLDOUT, first_validation_year=2000):
    cutoff = pd.Timestamp(holdout)
    folds = [
        ("annual_validation", pd.Timestamp(y, 1, 1),
         panel.loc[panel.signal_date.dt.year.eq(y) & panel.signal_date.lt(cutoff)])
        for y in range(first_validation_year, cutoff.year)
    ]
    folds.append(("frozen_holdout", cutoff, panel.loc[panel.signal_date.ge(cutoff)]))
    outputs, audit = [], []
    for phase, fit_cut, test in folds:
        train = panel.loc[panel.signal_date.lt(fit_cut) & panel.target_end.lt(fit_cut)]
        if train.signal_month.nunique() < 60 or test.empty:
            raise ValueError("insufficient data for specified fit or test window")
        if train.target_end.max() >= test.signal_date.min():
            raise AssertionError("train/test overlap")
        out = test[["asset", "signal_month", "feature_end", "signal_date", "target_start", "target_end", "target_vol"]].copy()
        out["phase"] = phase
        out["fit_cutoff"] = fit_cut
        out["trailing63"] = test.vol63.to_numpy()
        out["ewma"] = test.ewma.to_numpy()
        for name, features in [("ridge_base", BASE), ("ridge_factors", BASE + EXTRA)]:
            # Fixed hyperparameter; preprocessing learned only within each training fold.
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(train[features], train.target_vol)
            out[name] = np.maximum(0, model.predict(test[features]))
        outputs.append(out)
        audit.append({"phase": phase, "fit_cutoff": fit_cut, "train_rows": len(train),
                      "test_rows": len(test), "latest_training_target_end": train.target_end.max(),
                      "earliest_test_signal": test.signal_date.min(),
                      "latest_test_signal": test.signal_date.max()})
    predictions = pd.concat(outputs, ignore_index=True)
    if predictions.duplicated(["asset", "signal_date"]).any():
        raise AssertionError("duplicate prediction")
    return predictions, pd.DataFrame(audit)


def score(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for phase, phase_rows in pred.groupby("phase"):
        for group, g in [("ALL", phase_rows), *phase_rows.groupby("asset")]:
            for model in MODELS:
                err = g[model] - g.target_vol
                rows.append({"phase": phase, "asset": group, "model": model, "n": len(g),
                             "mae": err.abs().mean(), "rmse": np.sqrt(err.pow(2).mean())})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("public_demo_data"))
    p.add_argument("--output", type=Path, default=Path("results_public_demo"))
    p.add_argument("--download", action="store_true", help="Retrieve missing pinned archives from the official source")
    args = p.parse_args()
    raw = {k: parse_daily(verified_archive(k, args.data_dir, args.download), k) for k in SOURCES}
    industry, factors = validate_sample(raw["industry"], raw["factors"])
    panel = build_aggregate_panel(industry, factors)
    pred, audit = evaluate_aggregate(panel)
    metrics = score(pred)
    args.output.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output / "predictions.csv", index=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    (args.output / "run_metadata.json").write_text(json.dumps({
        "data_origin": "Kenneth French December 2024 historical archive; final revised CRSP FIZ vintage",
        "source_archives": {k: {"url": ARCHIVE + v[0], "sha256": v[1]} for k, v in SOURCES.items()},
        "full_source_rows": {k: len(v) for k, v in raw.items()},
        "full_source_dates": {k: [str(v.index.min().date()), str(v.index.max().date())] for k, v in raw.items()},
        "sample_start": str(industry.index.min().date()), "sample_end": str(industry.index.max().date()),
        "aligned_daily_dates": len(industry), "portfolios": list(industry.columns),
        "panel_rows": len(panel), "prediction_rows": len(pred),
        "holdout_start": HOLDOUT, "feature_lag": "one full calendar month lag at month-end",
        "train_purge": "target end strictly before fit cutoff",
        "caveat": "Revised archive, publication timestamps unavailable. Retrospective methodology demonstration; no true point-in-time, stock-level, ESG, alpha, or live-performance claims."
    }, indent=2), encoding="utf-8")
    print("HISTORICAL AGGREGATE DEMO - revised archive, not live or stock-level evidence")
    print(metrics.loc[metrics.asset.eq("ALL")].to_string(index=False))


if __name__ == "__main__":
    main()

