"""Philadelphia Fed RTDSM vintage reconstruction and revision-leakage diagnostic.

This is a macro data-engineering audit, not a forecast, investment strategy, or
claim that macro information improves the project's stock risk model.
"""
from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

RETRIEVED_ON = date(2026, 12, 9)
SIGNAL_START = "2000-01"
SIGNAL_END = "2025-12"
HISTORY_PAGE = "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history"
BASE_URL = "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/"


@dataclass(frozen=True)
class SeriesSpec:
    code: str
    filename: str
    url_hash: str
    sha256: str
    sheet: str
    obs_freq: str
    first_observation: str
    vintage_freq: str
    first_vintage: str

    @property
    def url(self):
        return f"{BASE_URL}{self.filename}?hash={self.url_hash}&sc_lang=en"

    @property
    def source_page(self):
        return f"https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/{self.code.lower()}"


SPECS = (
    SeriesSpec("RUC", "rucQvMd.xlsx", "A96BC0C2253B04EAEB8C4DC42D4F5CBA",
               "6d71ed02af7c0615104702115554c99f52e470a022c461b6acb56d5c8c5c4072",
               "ruc", "M", "1947-01", "Q-DEC", "1965Q4"),
    SeriesSpec("ROUTPUT", "routputMvQd.xlsx", "B3AD0AED9E268AA077E8D9B8AAF2AC83",
               "0e56c98420f66bb9b317665fe64d7fcbacf93dc2fa770c9e17ab491f57a1757f",
               "routput", "Q-DEC", "1947Q1", "M", "1965-11"),
    SeriesSpec("IPT", "iptMvMd.xlsx", "71A0CD9AD2C8828F0B041196CBFB7E5E",
               "8bb59c9c1632fe78f2c6910abe38295adba288ae6f7e0f074189c3da8996eaa4",
               "ipt", "M", "1919-01", "M", "1962-11"),
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    series: str
    lag: int
    transform: str
    units: str


FEATURES = (
    FeatureSpec("unemployment_rate_pct", "RUC", 0, "level", "percentage points"),
    FeatureSpec("unemployment_change_3m_pp", "RUC", 3, "difference", "percentage points"),
    FeatureSpec("real_gdp_growth_qoq_annualized_pct", "ROUTPUT", 1, "gdp_annualized_growth", "percent"),
    FeatureSpec("industrial_production_growth_yoy_pct", "IPT", 12, "growth", "percent"),
)


@dataclass(frozen=True)
class VintageTable:
    spec: SeriesSpec
    observation_periods: pd.PeriodIndex
    vintage_periods: pd.PeriodIndex
    availability_dates: np.ndarray
    vintage_labels: tuple[str, ...]
    values: np.ndarray


def vintage_available_on(spec: SeriesSpec, period: pd.Period) -> date:
    """Quarterly RUC mid-quarter documented date; monthly snapshots conservative month-end."""
    if spec.vintage_freq == "Q-DEC":
        if spec.code != "RUC":
            raise ValueError("quarterly convention only implemented for documented RUC")
        return date(period.year, period.quarter * 3 - 1, 15)
    # Publisher's monthly workbooks identify the month, not an intraday release
    # timestamp. Treat all data in that snapshot as available at month-end.
    return date(period.year, period.month, calendar.monthrange(period.year, period.month)[1])


def vintage_label(spec: SeriesSpec, period: pd.Period) -> str:
    kind, num = ("Q", period.quarter) if spec.vintage_freq == "Q-DEC" else ("M", period.month)
    return f"{spec.code}{period.year % 100:02d}{kind}{num}"


def observation_label(spec: SeriesSpec, period: pd.Period) -> str:
    if spec.obs_freq == "Q-DEC":
        return f"{period.year:04d}:Q{period.quarter}"
    return f"{period.year:04d}:{period.month:02d}"


def nonmissing_number(value, spec: SeriesSpec):
    if value is None or value == "#N/A":
        return np.nan
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{spec.code}: undocumented nonnumeric or nonfinite workbook cell")
    value = float(value)
    if (spec.code == "RUC" and not 0 <= value <= 100) or (spec.code != "RUC" and value <= 0):
        raise ValueError(f"{spec.code}: out-of-domain level")
    return value


def parse_rows(spec: SeriesSpec, cells) -> VintageTable:
    """Validate contiguous source labels and dates, then parse full vintage columns.

    Generate expected labels from the documented first vintage to disambiguate
    two-digit years, including the 1999-2000 boundary.
    """
    rows = iter(cells)
    header = next(rows, None)
    if header is None or len(header) < 2 or header[0] != "DATE":
        raise ValueError(f"{spec.code}: unexpected DATE header")
    vintage_periods = pd.period_range(spec.first_vintage, periods=len(header) - 1, freq=spec.vintage_freq)
    expected_headers = tuple(vintage_label(spec, p) for p in vintage_periods)
    if tuple(header[1:]) != expected_headers:
        raise ValueError(f"{spec.code}: duplicate, missing, out-of-order or unknown vintage label")
    avail = np.array([vintage_available_on(spec, p) for p in vintage_periods], dtype="datetime64[D]")
    if (np.diff(avail) <= np.timedelta64(0, "D")).any():
        raise ValueError("non-monotonic availability date")
    values = []
    first_obs = pd.Period(spec.first_observation, freq=spec.obs_freq)
    for i, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(f"{spec.code}: inconsistent source row width")
        expected_obs = first_obs + i
        if row[0] != observation_label(spec, expected_obs):
            raise ValueError(f"{spec.code}: duplicate, missing or out-of-order observation label")
        values.append([nonmissing_number(value, spec) for value in row[1:]])
    if not values:
        raise ValueError(f"{spec.code}: empty workbook")
    obs = pd.period_range(first_obs, periods=len(values), freq=spec.obs_freq)
    matrix = np.array(values, dtype=float)
    ends = np.array([p.end_time.date() for p in obs], dtype="datetime64[D]")
    if (np.isfinite(matrix) & (ends[:, None] > avail[None, :])).any():
        raise ValueError(f"{spec.code}: nonmissing observation ends after vintage availability date")
    return VintageTable(spec, obs, vintage_periods, avail, expected_headers, matrix)


def read_workbook(spec: SeriesSpec, path: Path) -> VintageTable:
    from openpyxl import load_workbook
    # Read only the documented sheet, never evaluate macros/formulas or external links.
    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        if workbook.sheetnames != [spec.sheet]:
            raise ValueError(f"{spec.code}: unrecognized worksheet layout")
        return parse_rows(spec, workbook[spec.sheet].iter_rows(values_only=True))
    finally:
        workbook.close()


def obtain_workbook(spec: SeriesSpec, directory: Path, download: bool) -> Path:
    path = directory / spec.filename
    if path.is_file():
        raw = path.read_bytes()
    elif download:
        request = urllib.request.Request(spec.url, headers={"User-Agent": "Macroeconomic vintage educational research"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.geturl() != spec.url:
                raise ValueError(f"{spec.code}: unexpected final source URL")
            raw = response.read(30_000_001)
    else:
        raise FileNotFoundError(f"{spec.filename}: supply pinned archive or --download")
    if len(raw) > 30_000_000 or not raw.startswith(b"PK") or hashlib.sha256(raw).hexdigest() != spec.sha256:
        raise ValueError(f"{spec.code}: source workbook hash changed; review and explicitly record a new vintage")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path


def latest_eligible_vintage(table: VintageTable, signal_date: date) -> int | None:
    """Strict day boundary: even exact same-day source availability is ineligible."""
    signal = np.datetime64(signal_date, "D")
    i = int(np.searchsorted(table.availability_dates, signal, side="left")) - 1
    return i if i >= 0 else None


def vintage_date_string(table: VintageTable, i: int) -> str:
    return str(table.availability_dates[i])


def feature_value(table: VintageTable, feature: FeatureSpec, obs_i: int, vintage_i: int):
    """Exact lag inside one column; no backfilling from an older or newer vintage."""
    if feature.series != table.spec.code:
        raise ValueError("feature/series mismatch")
    current = table.values[obs_i, vintage_i]
    if not np.isfinite(current):
        return None, "missing_observation"
    if feature.transform == "level":
        return float(current), "available"
    lag_i = obs_i - feature.lag
    if lag_i < 0 or not np.isfinite(table.values[lag_i, vintage_i]):
        return None, "missing_exact_lag_same_vintage"
    # Row index is valid only because the parser verified contiguous observation dates.
    if table.observation_periods[obs_i] - feature.lag != table.observation_periods[lag_i]:
        raise ValueError("non-exact observation lag")
    lagged = table.values[lag_i, vintage_i]
    if feature.transform == "difference":
        return float(current - lagged), "available"
    if lagged <= 0:
        return None, "nonpositive_growth_denominator"
    if feature.transform == "growth":
        return float((current / lagged - 1) * 100), "available"
    if feature.transform == "gdp_annualized_growth":
        return float(((current / lagged) ** 4 - 1) * 100), "available"
    raise ValueError("unknown feature transform")


def select_asof(table: VintageTable, feature: FeatureSpec, signal_date: date):
    """Build one feature from latest eligible vintage and its own latest observation."""
    row = {
        "signal_date": signal_date.isoformat(), "feature": feature.name, "series": feature.series,
        "units": feature.units, "source_vintage_label": None, "source_available_on": None,
        "observation_period": None, "observation_end": None, "exact_lag_period": None,
        "feature_value": None, "feature_status": "no_eligible_vintage",
        "vintage_age_days": None, "observation_age_days": None,
    }
    vintage_i = latest_eligible_vintage(table, signal_date)
    if vintage_i is None:
        return row
    available_on = date.fromisoformat(vintage_date_string(table, vintage_i))
    row.update(source_vintage_label=table.vintage_labels[vintage_i],
               source_available_on=available_on.isoformat(),
               vintage_age_days=(signal_date - available_on).days)
    observed = np.flatnonzero(np.isfinite(table.values[:, vintage_i]))
    if not len(observed):
        row["feature_status"] = "no_observations_in_selected_vintage"
        return row
    obs_i = int(observed[-1])
    period = table.observation_periods[obs_i]
    observation_end = period.end_time.date()
    if not (observation_end <= available_on < signal_date):
        raise AssertionError("feature availability boundary violated")
    value, status = feature_value(table, feature, obs_i, vintage_i)
    lag = str(period - feature.lag) if feature.lag else None
    row.update(observation_period=str(period), observation_end=observation_end.isoformat(),
               exact_lag_period=lag, feature_value=value, feature_status=status,
               observation_age_days=(signal_date - observation_end).days)
    return row


def retrospective_comparison(table: VintageTable, feature: FeatureSpec, asof: dict,
                             comparison_cutoff: date = RETRIEVED_ON):
    """Separate audit-only comparison; same observation period, not later observations."""
    row = {
        "signal_date": asof["signal_date"], "feature": feature.name, "series": feature.series,
        "units": feature.units, "observation_period": asof["observation_period"],
        "exact_lag_period": asof["exact_lag_period"],
        "asof_vintage_label": asof["source_vintage_label"], "asof_value": asof["feature_value"],
        "retrospective_vintage_label": None, "retrospective_available_on": None,
        "retrospective_value": None, "retrospective_minus_asof": None,
        "comparison_status": "missing_asof_feature", "retrospective_for_diagnostics_only": True,
    }
    if asof["feature_status"] != "available":
        return row
    revised_i = latest_eligible_vintage(table, comparison_cutoff)
    if revised_i is None:
        row["comparison_status"] = "no_eligible_comparison_vintage"
        return row
    if table.vintage_periods[revised_i] < table.vintage_periods[table.vintage_labels.index(asof["source_vintage_label"])]:
        raise ValueError("retrospective comparison vintage precedes the as-of vintage")
    obs = pd.Period(asof["observation_period"], freq=table.spec.obs_freq)
    obs_i = int(table.observation_periods.get_loc(obs))
    value, status = feature_value(table, feature, obs_i, revised_i)
    row.update(retrospective_vintage_label=table.vintage_labels[revised_i],
               retrospective_available_on=vintage_date_string(table, revised_i),
               retrospective_value=value)
    if status == "available":
        row.update(retrospective_minus_asof=float(value - asof["feature_value"]), comparison_status="comparable")
    else:
        row["comparison_status"] = "retrospective_" + status
    return row


def build_monthly_audit(tables: dict[str, VintageTable], start=SIGNAL_START, end=SIGNAL_END,
                        comparison_cutoff: date = RETRIEVED_ON):
    signals = [p.end_time.date() for p in pd.period_range(start, end, freq="M")]
    if not signals or signals[-1] >= comparison_cutoff:
        raise ValueError("analysis period must end before retrospective cutoff")
    features, diagnostics = [], []
    for signal in signals:
        for feature in FEATURES:
            table = tables[feature.series]
            row = select_asof(table, feature, signal)
            features.append(row)
            diagnostics.append(retrospective_comparison(table, feature, row, comparison_cutoff))
    asof = pd.DataFrame(features)
    revised = pd.DataFrame(diagnostics)
    if asof.duplicated(["signal_date","feature"]).any() or revised.duplicated(["signal_date","feature"]).any():
        raise ValueError("duplicate signal/feature record")
    # Separation protects downstream consumers: only asof output can contain feature_value.
    if any(c.startswith("retrospective") for c in asof.columns):
        raise AssertionError("retrospective data leaked into as-of feature table")
    return asof, revised


def summarize(asof: pd.DataFrame, revised: pd.DataFrame):
    result = {}
    for name, group in asof.groupby("feature", sort=True):
        usable = group.loc[group.feature_status.eq("available")]
        comp = revised.loc[revised.feature.eq(name) & revised.comparison_status.eq("comparable")]
        diffs = comp.retrospective_minus_asof.abs().to_numpy(dtype=float)
        result[name] = {
            "signal_months": int(len(group)),
            "available_signal_months": int(len(usable)),
            "unique_asof_observation_periods": int(usable.observation_period.nunique()),
            "observation_age_days_min": int(usable.observation_age_days.min()) if len(usable) else None,
            "observation_age_days_max": int(usable.observation_age_days.max()) if len(usable) else None,
            "vintage_age_days_min": int(usable.vintage_age_days.min()) if len(usable) else None,
            "vintage_age_days_max": int(usable.vintage_age_days.max()) if len(usable) else None,
            "comparable_signal_months": int(len(comp)),
            "changed_signal_months_abs_gt_1e_9": int((diffs > 1e-9).sum()),
            "mean_absolute_revision": float(diffs.mean()) if len(diffs) else None,
            "median_absolute_revision": float(np.median(diffs)) if len(diffs) else None,
            "max_absolute_revision": float(diffs.max()) if len(diffs) else None,
            "opposite_nonzero_sign_count": int((comp.asof_value * comp.retrospective_value < 0).sum()),
        }
    return result


def metadata(tables: dict[str, VintageTable], asof: pd.DataFrame, revised: pd.DataFrame):
    sources = {}
    for key, table in tables.items():
        i = latest_eligible_vintage(table, RETRIEVED_ON)
        sources[key] = {
            "source_page": table.spec.source_page, "source_url": table.spec.url,
            "sha256": table.spec.sha256, "sheet": table.spec.sheet,
            "observation_rows": len(table.observation_periods), "vintage_columns": len(table.vintage_periods),
            "first_observation_row": str(table.observation_periods.min()),
            "last_observation_row": str(table.observation_periods.max()),
            "first_vintage_label": table.vintage_labels[0],
            "last_vintage_label_in_file": table.vintage_labels[-1],
            "last_eligible_comparison_vintage_label": table.vintage_labels[i],
            "last_eligible_comparison_available_on": vintage_date_string(table, i),
            "nonmissing_cells": int(np.isfinite(table.values).sum()),
        }
    return {
        "data_source": "Federal Reserve Bank of Philadelphia Real-Time Data Set for Macroeconomists (RTDSM)",
        "source_catalog": HISTORY_PAGE,
        "pinned_workbooks_retrieved_on": RETRIEVED_ON.isoformat(),
        "sources": sources,
        "signal_period": [SIGNAL_START, SIGNAL_END],
        "source_availability_policy": {
            "RUC": "quarterly vintage day 15 of Feb/May/Aug/Nov, per documented mid-quarter convention",
            "ROUTPUT": "monthly vintage treated as available at calendar month-end (conservative)",
            "IPT": "monthly vintage treated as available at calendar month-end (conservative)",
            "eligibility": "available_on strictly less than calendar month-end signal date; exact same-day excluded",
            "observation": "latest nonmissing observation in selected vintage only; period end no later than vintage date",
            "growth": "exact prior observation period within same vintage; never splice levels across revisions/rebases",
        },
        "retrospective_cutoff": RETRIEVED_ON.isoformat(),
        "revision_policy": "Latest eligible snapshot at retrieval-date cutoff, compare same observation and exact lag; diagnostics only, never modeling inputs",
        "asof_rows": int(len(asof)),
        "revision_rows": int(len(revised)),
        "observed_features": summarize(asof, revised),
        "limitations": [
            "reconstructed publisher vintage history, not an independently verified per-release realtime feed",
            "calendar date conventions and month-end delay are conservative; no intraday or exchange-specific release certification",
            "quarterly RUC snapshots may be stale relative to monthly BLS releases; source-defined observation and vintage frequencies differ",
            "archive hashes pin observed bytes; source may be revised or unavailable later; no raw redistribution",
            "same-vintage growth avoids mechanical base period mixing, but redefinitions/revisions remain; retrospective comparator is unavailable historically",
            "no market return or stock-risk model joined or fitted; no alpha, portfolio or investment claim",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/macro_vintages"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results_macro_vintages"))
    args = parser.parse_args()
    tables = {spec.code: read_workbook(spec, obtain_workbook(spec, args.data_dir, args.download)) for spec in SPECS}
    asof, revised = build_monthly_audit(tables)
    result = metadata(tables, asof, revised)
    args.output.mkdir(parents=True, exist_ok=True)
    asof.to_csv(args.output/"asof_features.csv", index=False)
    revised.to_csv(args.output/"revision_diagnostics_only.csv", index=False)
    (args.output/"macro_provenance.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print("RTDSM vintage audit only; retrospective comparison is not an input feature.")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

