"""EPA/SEC issuer-linkage and prospective security-data contract; no stock backtest."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd

REPORTING_YEAR = 2023
EPA_RELEASE_ANNOUNCEMENT = "2024-10-14"
# The selected summary ZIP's publisher HTTP Last-Modified and workbook timestamp
# are 2024-10-15. This is a conservative date floor, not proof of release vintage.
EPA_DATE_FLOOR = "2024-10-15"
EPA_RETRIEVAL_DATE = "2026-12-09"
EPA_REPORTING_CUT = "2024-08-16"
SOURCES = {
    "summary": (
        "2023_data_summary_spreadsheets.zip",
        "https://www.epa.gov/system/files/other-files/2024-10/2023_data_summary_spreadsheets.zip",
        "895349c8008b7962dba68659c8187cec6b340d68be84ccb3f0e7fb6037bf8345",
    ),
    "parents": (
        "ghgp_data_parent_company.xlsb",
        "https://www.epa.gov/system/files/other-files/2024-10/ghgp_data_parent_company.xlsb",
        "5613dd8454b08deb160e3f1dec18c1a9b45464bc0ef8453c97989ea0d4fdbce2",
    ),
}
EPA_RELEASE_URL = "https://www.epa.gov/newsreleases/epa-releases-2023-data-collected-under-greenhouse-gas-reporting-program"

# Manually transcribed factual metadata from each official SEC EDGAR filing-index
# page, verified 2026-12-09. Accession numbers can use a filing agent's CIK; the
# index page separately identifies the named issuer and its own CIK.
# Deliberately not today's ticker list or an inferred security-level identifier.
ISSUERS = (
    ("EXXON MOBIL CORP", "0000034088", "0000034088-24-000018", "2024-02-28 16:37:18"),
    ("CHEVRON CORP", "0000093410", "0000093410-24-000013", "2024-02-26 16:07:14"),
    ("DUKE ENERGY CORP", "0001326160", "0001326160-24-000037", "2024-02-23 13:27:16"),
    ("NUCOR CORP", "0000073309", "0000950170-24-021195", "2024-02-27 16:21:09"),
    ("DOW INC.", "0001751788", "0001751788-24-000010", "2024-01-31 07:45:34"),
    ("STEEL DYNAMICS INC", "0001022671", "0001558370-24-002152", "2024-02-29 13:35:31"),
)
COVERAGE_NOTE = (
    "Reported U.S. direct point-emitter facility emissions, multiplied by "
    "reported parent ownership; partial coverage, not consolidated corporate emissions."
)
RETURN_MANIFEST_FIELDS = (
    "source_url", "retrieved_at_utc", "license_reference", "redistribution_policy",
    "coverage_definition", "historical_universe_definition", "corporate_action_method",
    "delisting_return_treatment", "security_id_namespace", "issuer_link_method",
    "availability_timestamp_method", "source_vintage_definition",
)
RETURN_FIELDS = (
    "security_id", "issuer_cik", "trade_date", "total_return", "currency",
    "listing_status", "return_available_at", "source_record_id", "source_vintage_id",
)


def normalize_name(value):
    """Only case, whitespace and one trailing punctuation mark. No fuzzy or affiliate matching."""
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().upper().split()).rstrip(".")


def facility_id(value):
    try:
        if isinstance(value, bool) or value is None:
            return None
        numeric = float(value)
        if not np.isfinite(numeric) or numeric <= 0 or numeric != int(numeric):
            return None
        return str(int(numeric))
    except (TypeError, ValueError, OverflowError):
        return None


def number(value):
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError, OverflowError):
        return np.nan


def verify_source(key: str, data_dir: Path, download: bool) -> Path:
    name, url, expected = SOURCES[key]
    path = data_dir / name
    if path.is_file():
        payload = path.read_bytes()
    elif download:
        request = urllib.request.Request(url, headers={"User-Agent": "Industry Risk Educational Research/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.geturl() != url:
                raise ValueError("unexpected final source URL")
            payload = response.read(40_000_001)
    else:
        raise FileNotFoundError(f"{name}: use --download or provide pinned official file")
    if len(payload) > 40_000_000 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"{name}: input hash changed; inspect provenance, do not silently accept")
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def read_direct_point_emitters(path: Path) -> pd.DataFrame:
    # Data-only parsing: never execute spreadsheet formulas or macros.
    from openpyxl import load_workbook
    with zipfile.ZipFile(path) as archive:
        member = archive.getinfo("ghgp_data_2023.xlsx")
        if member.file_size > 6_000_000:
            raise ValueError("unexpected workbook size")
        workbook = load_workbook(io.BytesIO(archive.read(member)), read_only=True, data_only=True)
    try:
        sheet = workbook["Direct Point Emitters"]
        rows = sheet.iter_rows(values_only=True)
        top = [next(rows) for _ in range(4)]
        if "2023" not in str(top[0][0]) or "8/16/2024" not in str(top[1][0]):
            raise ValueError("unexpected EPA reporting year or snapshot cut")
        if "metric tons of carbon dioxide equivalent" not in str(top[2][0]):
            raise ValueError("unexpected emissions units")
        columns = [str(value).strip() for value in top[3]]
        id_index = columns.index("Facility Id")
        em_index = columns.index("Total reported direct emissions")
        # Read only fields necessary to link and measure emissions coverage.
        records = [
            {"facility_id": facility_id(row[id_index]), "direct_tco2e": number(row[em_index])}
            for row in rows if row[id_index] is not None or row[em_index] is not None
        ]
        return pd.DataFrame(records, columns=["facility_id","direct_tco2e"])
    finally:
        workbook.close()


def read_parent_ownership(path: Path) -> pd.DataFrame:
    from pyxlsb import open_workbook
    # Binary workbook is parsed as data without launching Excel.
    with open_workbook(str(path)) as workbook:
        with workbook.get_sheet(str(REPORTING_YEAR)) as sheet:
            rows = sheet.rows(sparse=True)
            header = {str(c.v).strip(): c.c for c in next(rows)}
            indices = [header[col] for col in (
                "GHGRP FACILITY ID", "REPORTING YEAR",
                "PARENT COMPANY NAME", "PARENT CO. PERCENT OWNERSHIP",
            )]
            records = []
            for row in rows:
                values = {c.c: c.v for c in row}
                ident, year, name, share = (values.get(i) for i in indices)
                if all(value is None for value in (ident, year, name, share)):
                    continue
                if number(year) != REPORTING_YEAR:
                    raise ValueError("unexpected non-2023 ownership observation")
                records.append({
                    "facility_id": facility_id(ident),
                    "parent_name": normalize_name(name),
                    "ownership_percent": number(share),
                })
    return pd.DataFrame(records, columns=["facility_id", "parent_name", "ownership_percent"])


def clean_direct(frame: pd.DataFrame):
    known = frame.facility_id.notna()
    duplicate = frame.loc[known, "facility_id"].duplicated(keep=False)
    duplicate_ids = set(frame.loc[known, "facility_id"].loc[duplicate])
    valid_number = np.isfinite(frame.direct_tco2e) & frame.direct_tco2e.ge(0)
    keep = known & valid_number & ~frame.facility_id.isin(duplicate_ids)
    clean = frame.loc[keep].copy()
    return clean, {
        "direct_input_rows": int(len(frame)),
        "direct_invalid_id_rows": int((~known).sum()),
        "direct_invalid_emissions_rows": int((known & ~valid_number).sum()),
        "direct_duplicated_facility_ids_excluded": len(duplicate_ids),
        "direct_valid_facilities": int(len(clean)),
        "direct_valid_tco2e": float(clean.direct_tco2e.sum()),
    }


def clean_ownership(frame: pd.DataFrame):
    known = frame.loc[frame.facility_id.notna()].copy()
    known["row_valid"] = (
        known.parent_name.ne("") & np.isfinite(known.ownership_percent)
        & known.ownership_percent.gt(0) & known.ownership_percent.le(100)
    )
    grouped = known.groupby("facility_id", sort=True)
    checks = grouped.agg(
        all_rows_valid=("row_valid","all"),
        rows=("parent_name","size"),
        unique_names=("parent_name","nunique"),
        total_percent=("ownership_percent","sum"),
    )
    # Full allocation required, within 0.01 percentage points for numeric rounding.
    checks["complete_share"] = np.isclose(checks.total_percent, 100, rtol=0, atol=0.01)
    checks["duplicate_name"] = checks.rows.ne(checks.unique_names)
    checks["eligible"] = checks.all_rows_valid & checks.complete_share & ~checks.duplicate_name
    clean = known.loc[known.facility_id.isin(checks.index[checks.eligible])].drop(columns="row_valid")
    stats = {
        "parent_input_rows": int(len(frame)),
        "parent_invalid_id_rows": int(frame.facility_id.isna().sum()),
        "parent_reported_facilities": int(len(checks)),
        "parent_invalid_assignment_facilities": int((~checks.all_rows_valid).sum()),
        "parent_incomplete_share_facilities": int((~checks.complete_share).sum()),
        "parent_duplicate_name_facilities": int(checks.duplicate_name.sum()),
        "parent_eligible_facilities": int(checks.eligible.sum()),
        "parent_eligible_rows": int(len(clean)),
    }
    return clean, checks, stats


def issuer_records():
    rows = []
    for name, cik, accession, accepted in ISSUERS:
        if not re.fullmatch(r"\d{10}", cik) or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            raise ValueError("unexpected SEC identifier")
        raw = datetime.strptime(accepted, "%Y-%m-%d %H:%M:%S")
        if raw.date() <= date(REPORTING_YEAR, 12, 31):
            raise ValueError("SEC filing acceptance before fiscal period end")
        rows.append({
            "parent_name": normalize_name(name), "sec_filer_name": name,
            "issuer_cik": cik, "sec_accession": accession, "sec_form": "10-K",
            "sec_period_end": f"{REPORTING_YEAR}-12-31",
            "sec_accepted_as_displayed": accepted,
            "sec_accepted_date": str(raw.date()),
            "sec_index_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm",
            "sec_review_date": EPA_RETRIEVAL_DATE,
        })
    issuers = pd.DataFrame(rows)
    if issuers.parent_name.duplicated().any() or issuers.issuer_cik.duplicated().any():
        raise ValueError("ambiguous manual issuer registry")
    return issuers


def linkage_pilot(direct: pd.DataFrame, ownership: pd.DataFrame):
    """Name candidates only; no inferred parent-subsidiary map or historical identity certification."""
    direct_clean, direct_stats = clean_direct(direct)
    owner_clean, owner_checks, owner_stats = clean_ownership(ownership)
    linked = owner_clean.merge(direct_clean, on="facility_id", how="inner", validate="many_to_one")
    linked["allocated_tco2e"] = linked.direct_tco2e * linked.ownership_percent / 100
    linked_facilities = direct_clean.loc[direct_clean.facility_id.isin(linked.facility_id)]
    if not np.isclose(
        linked.allocated_tco2e.sum(), linked_facilities.direct_tco2e.sum(), rtol=0.00011, atol=0.01
    ):
        raise AssertionError("facility emission allocation does not reconcile")
    cohort = issuer_records()
    candidate = linked.merge(cohort, on="parent_name", how="inner", validate="many_to_one")
    summary = candidate.groupby("parent_name").agg(
        matched_direct_facilities=("facility_id","nunique"),
        covered_name_share_tco2e=("allocated_tco2e","sum"),
    ).reset_index()
    all_name_rows = ownership.loc[ownership.parent_name.isin(cohort.parent_name)]
    all_name_direct = all_name_rows.loc[all_name_rows.facility_id.isin(direct_clean.facility_id)]
    raw_counts = all_name_rows.groupby("parent_name").facility_id.nunique().rename("all_reporting_facilities_named")
    direct_counts = all_name_direct.groupby("parent_name").facility_id.nunique().rename("direct_facilities_named_before_ownership_gate")
    result = cohort.merge(raw_counts, on="parent_name", how="left", validate="one_to_one")
    result = result.merge(direct_counts, on="parent_name", how="left", validate="one_to_one")
    result = result.merge(summary, on="parent_name", how="left", validate="one_to_one")
    for col in ("all_reporting_facilities_named", "direct_facilities_named_before_ownership_gate", "matched_direct_facilities"):
        result[col] = result[col].fillna(0).astype(int)
    # An unmatched issuer has no estimate, not zero emissions.
    result["reporting_year"] = REPORTING_YEAR
    result["earliest_source_date_floor"] = result.sec_accepted_date.map(lambda d: max(d, EPA_DATE_FLOOR))
    result["actual_first_availability_confirmed"] = False
    result["historical_join_eligible"] = False
    result["link_status"] = np.where(
        result.matched_direct_facilities.gt(0), "exact_name_candidate_not_entity_certified", "unmatched"
    )
    result["coverage_note"] = COVERAGE_NOTE
    stats = {
        **direct_stats, **owner_stats,
        "direct_with_any_reported_parent": int(direct_clean.facility_id.isin(owner_checks.index).sum()),
        "direct_with_complete_valid_parent_allocation": int(len(linked_facilities)),
        "direct_valid_parent_linked_tco2e": float(linked_facilities.direct_tco2e.sum()),
        "direct_allocated_tco2e": float(linked.allocated_tco2e.sum()),
        "direct_linked_coverage_fraction": float(len(linked_facilities) / max(1, len(direct_clean))),
        "candidate_issuers": int(len(cohort)),
        "candidate_issuers_with_eligible_direct_match": int(result.matched_direct_facilities.gt(0).sum()),
        "candidate_unique_direct_facilities": int(candidate.facility_id.nunique()),
        "candidate_facility_parent_edges": int(len(candidate)),
        "candidate_covered_name_share_tco2e": float(candidate.allocated_tco2e.sum()),
        "historical_model_eligible_rows": 0,
    }
    return result, stats


def validate_security_returns(frame: pd.DataFrame, manifest: dict):
    """Structural checks only; a supplied contract is not proof of coverage, license or availability."""
    missing = set(RETURN_FIELDS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing security return fields: {sorted(missing)}")
    if not all(isinstance(manifest.get(key),str) and manifest[key].strip() for key in RETURN_MANIFEST_FIELDS):
        raise ValueError("incomplete source and permission/coverage manifest")
    try:
        retrieved = datetime.fromisoformat(manifest["retrieved_at_utc"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("retrieved_at_utc must be an explicit UTC timestamp") from exc
    if retrieved.utcoffset() != timezone.utc.utcoffset(retrieved):
        raise ValueError("retrieved_at_utc must be an explicit UTC timestamp")
    out = frame.loc[:, list(RETURN_FIELDS)].copy()
    for col in RETURN_FIELDS:
        if out[col].isna().any() or out[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"missing required value in {col}")
    if out.empty:
        raise ValueError("no security return observations")
    if not out.issuer_cik.astype(str).str.fullmatch(r"\d{10}").all():
        raise ValueError("issuer_cik must be zero-padded; CIK is not security_id")
    if out.security_id.astype(str).eq(out.issuer_cik.astype(str)).any():
        raise ValueError("security-level identifier cannot substitute issuer CIK")
    if not out.trade_date.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("trade_date must use YYYY-MM-DD")
    dates = pd.to_datetime(out.trade_date, format="%Y-%m-%d", errors="raise")
    if not out.return_available_at.astype(str).str.fullmatch(r".*[T ].*(?:Z|[+-]\d{2}:\d{2})").all():
        raise ValueError("explicit time zone required for return_available_at")
    avail = pd.to_datetime(out.return_available_at, utc=True, errors="raise", format="ISO8601")
    # All candidate inputs are prospective US listings: compare availability
    # date in New York to exchange trade date; modeling would need exact closes.
    if (avail.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize() < dates).any():
        raise ValueError("return availability precedes trade date")
    if (avail > pd.Timestamp(retrieved)).any():
        raise ValueError("return availability follows documented retrieval")
    returns = pd.to_numeric(out.total_return, errors="raise")
    if not np.isfinite(returns).all() or returns.lt(-1).any():
        raise ValueError("invalid decimal total returns")
    if not out.currency.astype(str).eq("USD").all():
        raise ValueError("pilot contract requires USD total returns")
    if not out.listing_status.isin(["active","delisted"]).all():
        raise ValueError("unknown listing status")
    if out.assign(trade_date=dates).duplicated(["security_id","trade_date"]).any():
        raise ValueError("duplicate security/date, resolve vintage before modeling")
    for _, group in out.assign(trade_date=dates).sort_values("trade_date").groupby("security_id"):
        terminal = group.loc[group.listing_status.eq("delisted"), "trade_date"]
        if len(terminal) > 1 or (len(terminal) and terminal.iloc[0] != group.trade_date.max()):
            raise ValueError("observations after a terminal delisting row")
    return {
        "rows": int(len(out)), "securities": int(out.security_id.nunique()),
        "issuers": int(out.issuer_cik.nunique()), "date_min": str(dates.min().date()),
        "date_max": str(dates.max().date()),
        "delisting_rows": int(out.listing_status.eq("delisted").sum()),
        "structural_checks_pass": True,
        "model_eligible": False,
        "note": "Manual review of source permission, actual universe, missing dates, actions, delistings, issuer/security links, and vintages still required.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/environmental_pilot"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results_environmental_pilot"))
    parser.add_argument("--validate-returns", type=Path)
    parser.add_argument("--return-manifest", type=Path)
    args = parser.parse_args()
    if args.validate_returns:
        if not args.return_manifest:
            parser.error("--return-manifest is required with --validate-returns")
        frame = pd.read_csv(args.validate_returns, dtype={"security_id":str,"issuer_cik":str})
        print(json.dumps(validate_security_returns(frame,json.loads(args.return_manifest.read_text())), indent=2))
        return
    paths = {key:verify_source(key,args.data_dir,args.download) for key in SOURCES}
    result, stats = linkage_pilot(read_direct_point_emitters(paths["summary"]),read_parent_ownership(paths["parents"]))
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output/"issuer_candidates.csv",index=False)
    provenance = {
        "scope": COVERAGE_NOTE, "reporting_year": REPORTING_YEAR,
        "epa_reporting_cut": EPA_REPORTING_CUT,
        "epa_announced_release_date": EPA_RELEASE_ANNOUNCEMENT,
        "epa_release_url": EPA_RELEASE_URL,
        "epa_conservative_source_date_floor": EPA_DATE_FLOOR,
        "verified_snapshot_observed_on": EPA_RETRIEVAL_DATE,
        "sources": {key:{"filename":v[0],"url":v[1],"sha256":v[2]} for key,v in SOURCES.items()},
        "sec_source_method": "Six manually verified official archived filing index records; direct downloading denied 403 in test environment.",
        "identity_policy": "Name-only candidates; issuer CIK is not a security identifier. No fuzzy mapping or affiliate inferences.",
        "return_source": "Unavailable; prospective validation contract only.",
        "model_eligible": False,
        "coverage_audit": stats,
    }
    (args.output/"coverage_and_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print("EPA/SEC coverage pilot only - no stock returns, model or ESG signal")
    print(result[["issuer_cik","parent_name","matched_direct_facilities","covered_name_share_tco2e","historical_join_eligible"]].to_string(index=False))
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    main()

