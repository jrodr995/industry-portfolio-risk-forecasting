"""Offline fixtures exercise eligibility gates; fixtures are fabricated, not EPA/SEC observations."""
import hashlib
import numpy as np
import pandas as pd
import pytest

from environmental_foundation import (
    EPA_DATE_FLOOR,
    RETURN_MANIFEST_FIELDS,
    clean_direct,
    clean_ownership,
    facility_id,
    issuer_records,
    linkage_pilot,
    normalize_name,
    validate_security_returns,
    verify_source,
)


def test_exact_name_and_id_rules():
    assert normalize_name("  Dow  Inc. ") == "DOW INC"
    assert normalize_name("Chevron USA Inc") != normalize_name("Chevron Corp")
    assert facility_id(1000001.0) == "1000001"
    assert facility_id(1000001.5) is None
    assert facility_id(None) is None
    assert facility_id(True) is None


def test_pinned_source_hash(tmp_path, monkeypatch):
    import environmental_foundation as mod
    path = tmp_path / "example.zip"
    path.write_bytes(b"test archive")
    expected = hashlib.sha256(b"test archive").hexdigest()
    monkeypatch.setitem(mod.SOURCES, "fixture", (path.name, "https://www.epa.gov/example.zip", expected))
    assert verify_source("fixture", tmp_path, False) == path
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash changed"):
        verify_source("fixture", tmp_path, False)


def _epa_fixtures():
    direct = pd.DataFrame({
        "facility_id": ["1", "2", "3", "4", "5", "5", "6", "7", "8", "9"],
        "direct_tco2e": [100., 20., 10., 15., 9., 9., -1., np.nan, 0., 70.],
    })
    owner = pd.DataFrame([
        ("1", "EXXON MOBIL CORP", 30.), ("1", "CHEVRON CORP", 70.),
        ("2", "EXXON MOBIL CORP", 90.),  # incomplete
        ("3", "NUCOR CORP", 30.), ("3", "NUCOR CORP", 70.),  # duplicated name
        ("4", "CHEVRON USA INC", 100.),  # no alias inference
        ("5", "DOW INC", 100.),  # invalid duplicate emission rows
        ("6", "DOW INC", 100.),
        ("7", "DOW INC", 100.),
        ("8", "STEEL DYNAMICS INC", 100.),  # explicit zero vs unknown
        ("9", "EXXON MOBIL CORP", 100.), ("9", "", np.nan),  # invalid assignment
    ], columns=["facility_id","parent_name","ownership_percent"])
    return direct, owner


def test_invalid_direct_rows_are_excluded_without_deduplicating():
    direct, _ = _epa_fixtures()
    clean, stats = clean_direct(direct)
    assert set(clean.facility_id) == {"1","2","3","4","8","9"}
    assert stats["direct_duplicated_facility_ids_excluded"] == 1
    assert stats["direct_invalid_emissions_rows"] == 2


def test_ownership_gate_excludes_entire_ambiguous_facility():
    _, owner = _epa_fixtures()
    clean, checks, stats = clean_ownership(owner)
    assert not checks.loc[["2","3","9"],"eligible"].any()
    assert not clean.facility_id.isin(["2","3","9"]).any()
    assert stats["parent_incomplete_share_facilities"] == 1
    assert stats["parent_duplicate_name_facilities"] == 1
    assert stats["parent_invalid_assignment_facilities"] == 1


def test_candidate_allocation_and_release_gate():
    result, stats = linkage_pilot(*_epa_fixtures())
    by_name = result.set_index("parent_name")
    assert by_name.loc["EXXON MOBIL CORP","covered_name_share_tco2e"] == pytest.approx(30)
    assert by_name.loc["CHEVRON CORP","covered_name_share_tco2e"] == pytest.approx(70)
    assert by_name.loc["STEEL DYNAMICS INC","covered_name_share_tco2e"] == 0
    assert pd.isna(by_name.loc["DOW INC","covered_name_share_tco2e"])
    assert pd.isna(by_name.loc["NUCOR CORP","covered_name_share_tco2e"])
    assert not result.historical_join_eligible.any()
    assert not result.actual_first_availability_confirmed.any()
    assert result.earliest_source_date_floor.eq(EPA_DATE_FLOOR).all()
    assert stats["candidate_unique_direct_facilities"] == 2
    assert stats["candidate_facility_parent_edges"] == 3
    assert stats["historical_model_eligible_rows"] == 0


def test_curated_sec_registry_uses_filer_cik_not_accession_prefix():
    cohort = issuer_records()
    nue = cohort.loc[cohort.parent_name.eq("NUCOR CORP")].iloc[0]
    assert nue.issuer_cik == "0000073309"
    assert not nue.sec_accession.startswith(nue.issuer_cik)
    assert "/73309/" in nue.sec_index_url
    assert cohort.sec_form.eq("10-K").all()
    assert (cohort.sec_accepted_date > cohort.sec_period_end).all()


def _return_fixture():
    manifest = {k: f"fabricated unit-test declaration for {k}" for k in RETURN_MANIFEST_FIELDS}
    manifest["retrieved_at_utc"] = "2024-02-01T00:00:00Z"
    frame = pd.DataFrame([
        {"security_id":"TEST-PERM-001","issuer_cik":"0000000001","trade_date":"2024-01-02",
         "total_return":.01,"currency":"USD","listing_status":"active",
         "return_available_at":"2024-01-02T22:30:00Z","source_record_id":"row1","source_vintage_id":"v1"},
        {"security_id":"TEST-PERM-001","issuer_cik":"0000000001","trade_date":"2024-01-03",
         "total_return":-1.,"currency":"USD","listing_status":"delisted",
         "return_available_at":"2024-01-03T23:15:00Z","source_record_id":"row2","source_vintage_id":"v1"},
        {"security_id":"TEST-PERM-002","issuer_cik":"0000000001","trade_date":"2024-01-02",
         "total_return":.02,"currency":"USD","listing_status":"active",
         "return_available_at":"2024-01-02T22:30:00Z","source_record_id":"row3","source_vintage_id":"v1"},
    ])
    return frame,manifest


def test_valid_structural_contract_is_never_model_eligibility():
    frame, manifest = _return_fixture()
    result = validate_security_returns(frame,manifest)
    assert result["rows"] == 3 and result["securities"] == 2 and result["issuers"] == 1
    assert result["delisting_rows"] == 1
    assert result["structural_checks_pass"] is True
    assert result["model_eligible"] is False


def test_missing_return_manifest_rejected():
    frame, manifest = _return_fixture()
    del manifest["license_reference"]
    with pytest.raises(ValueError,match="manifest"):
        validate_security_returns(frame,manifest)


@pytest.mark.parametrize(("column","value","error"), [
    ("issuer_cik","1","zero-padded"),
    ("security_id","0000000001","substitute"),
    ("trade_date","2024-1-2","YYYY-MM-DD"),
    ("return_available_at","2024-01-02T22:30:00","time zone"),
    ("return_available_at","2024-01-01T18:30:00Z","precedes trade date"),
    ("total_return",-1.1,"invalid decimal"),
    ("total_return",np.inf,"invalid decimal"),
    ("listing_status","missing","listing status"),
    ("currency","EUR","USD"),
])
def test_contract_invalid_values(column,value,error):
    frame, manifest = _return_fixture()
    frame.loc[0,column] = value
    with pytest.raises(ValueError, match=error):
        validate_security_returns(frame,manifest)


def test_contract_rejects_duplicates_and_post_delisting_rows():
    frame, manifest = _return_fixture()
    with pytest.raises(ValueError,match="duplicate"):
        validate_security_returns(pd.concat([frame,frame.iloc[[0]]],ignore_index=True),manifest)
    after = frame.iloc[[0]].copy()
    after["trade_date"]="2024-01-04"
    after["return_available_at"]="2024-01-04T22:30:00Z"
    with pytest.raises(ValueError,match="terminal delisting"):
        validate_security_returns(pd.concat([frame,after],ignore_index=True),manifest)



def test_return_manifest_utc_retrieval_and_availability_boundary():
    frame, manifest = _return_fixture()
    manifest["retrieved_at_utc"] = "2024-02-01"
    with pytest.raises(ValueError,match="explicit UTC"):
        validate_security_returns(frame,manifest)
    manifest["retrieved_at_utc"] = "2024-01-02T22:00:00Z"
    with pytest.raises(ValueError,match="follows documented retrieval"):
        validate_security_returns(frame,manifest)
