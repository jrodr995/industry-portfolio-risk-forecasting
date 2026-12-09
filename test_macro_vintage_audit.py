"""Vintage availability and revision diagnostics, using synthetic fixtures only."""
from dataclasses import replace
from datetime import date
import hashlib

import numpy as np
import pandas as pd
import pytest

from macro_vintage_audit import (
    SPECS, FEATURES, build_monthly_audit, obtain_workbook, observation_label,
    parse_rows, retrospective_comparison, select_asof, vintage_available_on,
    vintage_label,
)


def ruc():
    spec = replace(SPECS[0], first_observation="1999-06", first_vintage="1999Q4")
    periods = pd.period_range("1999-06", "2000-04", freq="M")
    vintages = pd.period_range("1999Q4", periods=3, freq="Q-DEC")
    return parse_rows(spec, [
        ["DATE", *[vintage_label(spec, v) for v in vintages]],
        *[[observation_label(spec, p), *[
            4 + i * .1 + j * .05 if p.end_time.date() <= vintage_available_on(spec, v)
            else "#N/A" for j, v in enumerate(vintages)
        ]] for i, p in enumerate(periods)],
    ])


def gdp_rows():
    return [
        ["DATE", "ROUTPUT99M12", "ROUTPUT00M1", "ROUTPUT00M2"],
        ["1999:Q1", 100, 200, 400],
        ["1999:Q2", 102, 204, 408],
        ["1999:Q3", 105, 210, 450],
        ["1999:Q4", "#N/A", 220, 460],
    ]


def gdp(rows=None):
    spec = replace(SPECS[1], first_observation="1999Q1", first_vintage="1999-12")
    return parse_rows(spec, rows if rows is not None else gdp_rows())


def ip():
    spec = replace(SPECS[2], first_observation="1999-01", first_vintage="2000-02")
    periods = pd.period_range("1999-01", "2000-02", freq="M")
    return parse_rows(spec, [
        ["DATE", "IPT00M2", "IPT00M3"],
        *[[observation_label(spec, p), 100 + i if i < 13 else "#N/A", 200 + 3 * i]
          for i, p in enumerate(periods)],
    ])


def test_quarterly_release_strict_boundary_and_same_vintage_change():
    table = ruc()
    rate_before = select_asof(table, FEATURES[0], date(2000, 2, 15))
    rate_after = select_asof(table, FEATURES[0], date(2000, 2, 16))
    assert rate_before["source_vintage_label"] == "RUC99Q4"
    assert rate_before["observation_period"] == "1999-10"
    assert rate_after["source_vintage_label"] == "RUC00Q1"
    assert rate_after["observation_period"] == "2000-01"
    assert rate_after["source_available_on"] == "2000-02-15"
    change = select_asof(table, FEATURES[1], date(2000, 2, 29))
    assert change["feature_value"] == pytest.approx(.3)
    assert change["exact_lag_period"] == "1999-10"
    assert select_asof(table, FEATURES[0], date(1999, 11, 15))["feature_status"] == "no_eligible_vintage"


def test_gdp_monthly_strict_boundary_growth_and_same_period_comparison():
    table = gdp()
    historical = select_asof(table, FEATURES[2], date(2000, 1, 31))
    assert historical["source_vintage_label"] == "ROUTPUT99M12"
    assert historical["observation_period"] == "1999Q3"
    assert historical["feature_value"] == pytest.approx(100*((105/102)**4 - 1))
    next_day = select_asof(table, FEATURES[2], date(2000, 2, 1))
    assert next_day["source_vintage_label"] == "ROUTPUT00M1"
    assert next_day["observation_period"] == "1999Q4"
    assert next_day["feature_value"] == pytest.approx(100*((220/210)**4 - 1))
    assert select_asof(table, FEATURES[2], date(2000, 2, 29))["source_vintage_label"] == "ROUTPUT00M1"
    comparison = retrospective_comparison(table, FEATURES[2], historical, date(2000, 3, 1))
    assert comparison["retrospective_vintage_label"] == "ROUTPUT00M2"
    assert comparison["observation_period"] == historical["observation_period"]
    assert comparison["exact_lag_period"] == historical["exact_lag_period"]
    assert comparison["retrospective_value"] == pytest.approx(100*((450/408)**4 - 1))
    assert comparison["retrospective_for_diagnostics_only"] is True


def test_missing_exact_lag_is_not_filled_from_other_vintage():
    rows = gdp_rows()
    rows[3][2] = "#N/A"
    out = select_asof(gdp(rows), FEATURES[2], date(2000, 2, 1))
    assert out["observation_period"] == "1999Q4"
    assert out["feature_status"] == "missing_exact_lag_same_vintage"
    assert out["feature_value"] is None


def test_ip_yoy_and_future_vintage_cannot_change_earlier_feature():
    table = ip()
    feature = FEATURES[3]
    signal = date(2000, 3, 1)
    initial = select_asof(table, feature, signal)
    assert initial["source_available_on"] == "2000-02-29"
    assert initial["observation_period"] == "2000-01"
    assert initial["exact_lag_period"] == "1999-01"
    assert initial["feature_value"] == pytest.approx(12)
    mutated = table.values.copy()
    mutated[12, 1] += 4
    changed = replace(table, values=mutated)
    assert initial == select_asof(changed, feature, signal)
    old = retrospective_comparison(table, feature, initial, date(2000, 4, 1))
    new = retrospective_comparison(changed, feature, initial, date(2000, 4, 1))
    assert new["retrospective_value"] != old["retrospective_value"]
    assert new["asof_value"] == old["asof_value"]


@pytest.mark.parametrize("row,col,bad,match", [
    (0, 2, "ROUTPUT99M12", "vintage label"),
    (0, 2, "ROUTPUT00M2", "vintage label"),
    (2, 0, "1999:Q1", "observation label"),
    (1, 1, "bad", "nonnumeric"),
    (1, 1, 0, "out-of-domain"),
    (1, 1, np.inf, "nonfinite"),
    (4, 1, 150, "ends after vintage"),
])
def test_invalid_source_rejected(row, col, bad, match):
    rows = gdp_rows()
    rows[row][col] = bad
    if match == "ends after vintage":
        rows[0] = ["DATE", "ROUTPUT99M11", "ROUTPUT99M12", "ROUTPUT00M1"]
        spec = replace(SPECS[1], first_observation="1999Q1", first_vintage="1999-11")
        with pytest.raises(ValueError, match=match):
            parse_rows(spec, rows)
    else:
        with pytest.raises(ValueError, match=match):
            gdp(rows)


def test_pinned_cache_fails_closed(tmp_path):
    raw = b"PK synthetic fixture"
    spec = replace(SPECS[0], sha256=hashlib.sha256(raw).hexdigest())
    path = tmp_path / spec.filename
    path.write_bytes(raw)
    assert obtain_workbook(spec, tmp_path, False) == path
    path.write_bytes(raw + b"unexpected")
    with pytest.raises(ValueError, match="hash changed"):
        obtain_workbook(spec, tmp_path, False)


def test_audit_tables_separated_and_boundary_enforced():
    tables = {"RUC": ruc(), "ROUTPUT": gdp(), "IPT": ip()}
    asof, revised = build_monthly_audit(tables, "2000-02", "2000-03", date(2000, 4, 1))
    assert len(asof) == len(revised) == 8
    assert not asof.duplicated(["signal_date", "feature"]).any()
    assert not any(col.startswith("retrospective") for col in asof)
    assert revised["retrospective_for_diagnostics_only"].all()
    eligible = asof.dropna(subset=["source_available_on"])
    assert (eligible["source_available_on"] < eligible["signal_date"]).all()
    with pytest.raises(ValueError, match="must end before"):
        build_monthly_audit(tables, "2000-02", "2000-04", date(2000, 4, 30))

