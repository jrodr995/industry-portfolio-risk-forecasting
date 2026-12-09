"""Offline tests for archive parsing, feature chronology and frozen holdout."""
import numpy as np
import pandas as pd
import pytest

from public_factor_demo import (
    INDUSTRIES, FACTORS, parse_daily, validate_sample, build_aggregate_panel,
    evaluate_aggregate,
)


def _factor_csv(rows):
    return ("202412 CRSP database\n\n," + ",".join(FACTORS) + "\n" + "\n".join(rows) + "\n\nCopyright\n").encode()


def test_factor_units_and_sentinel():
    frame = parse_daily(_factor_csv(["19900102,1.5,-99.99,-999,0.01"]), "factors")
    assert frame.iloc[0]["Mkt-RF"] == pytest.approx(0.015)
    assert np.isnan(frame.iloc[0]["SMB"]) and np.isnan(frame.iloc[0]["HML"])
    assert frame.iloc[0]["RF"] == pytest.approx(0.0001)


def test_duplicate_date_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_daily(_factor_csv(["19900102,1,1,1,1", "19900102,2,2,2,2"]), "factors")


def test_archive_vintage_rejected():
    with pytest.raises(ValueError, match="vintage"):
        parse_daily(_factor_csv(["19900102,1,1,1,1"]).replace(b"202412", b"202501"), "factors")


def test_value_weighted_only():
    header = "," + ",".join(INDUSTRIES)
    vw = "19900102," + ",".join(["1"] * 10)
    ew = "19900102," + ",".join(["99"] * 10)
    raw = f"202412 CRSP database\nAverage Value Weighted Returns -- Daily\n{header}\n{vw}\n\nAverage Equal Weighted Returns -- Daily\n{header}\n{ew}\n".encode()
    table = parse_daily(raw, "industry")
    assert len(table) == 1
    assert np.allclose(table.to_numpy(), 0.01)


def _fixtures():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2000-01-01", "2010-12-31")
    factors = pd.DataFrame(rng.normal(0, .007, (len(dates), 4)), index=dates, columns=FACTORS)
    industry = pd.DataFrame(rng.normal(0, .01, (len(dates), 2)), index=dates, columns=["one", "two"])
    return industry, factors


def test_date_coverage_and_missing_values_rejected():
    i, f = _fixtures()
    with pytest.raises(ValueError, match="dates differ"):
        validate_sample(i, f.drop(f.index[8]), "2000-01-01", "2010-12-31")
    i.iloc[4, 0] = np.nan
    with pytest.raises(ValueError, match="invalid sample"):
        validate_sample(i, f, "2000-01-01", "2010-12-31")


def test_feature_lag_and_monthly_label():
    i, f = _fixtures()
    panel = build_aggregate_panel(i, f)
    row = panel[(panel.asset == "one") & (panel.signal_month == "2008-02")].iloc[0]
    assert row.feature_end.to_period("M") == pd.Period("2008-01")
    assert row.signal_date.to_period("M") == pd.Period("2008-02")
    assert row.target_start.to_period("M") == pd.Period("2008-03")
    assert row.target_end.to_period("M") == pd.Period("2008-03")
    trailing = i.loc[:row.feature_end, "one"].tail(63)
    assert row.vol63 == pytest.approx(trailing.std(ddof=0) * np.sqrt(252))
    actual = i.loc["2008-03", "one"]
    assert row.target_vol == pytest.approx(actual.std(ddof=0) * np.sqrt(252))


def test_future_perturbation_does_not_change_features():
    i, f = _fixtures()
    a = build_aggregate_panel(i, f)
    i.loc["2008-02":] *= 10
    f.loc["2008-02":] *= 10
    b = build_aggregate_panel(i, f)
    cols = ["vol63", "ewma", "market_beta63", "hml_vol63"]
    x = a.loc[a.signal_month.eq("2008-02"), cols]
    y = b.loc[b.signal_month.eq("2008-02"), cols]
    assert np.allclose(x, y)


def test_purged_frozen_holdout_is_invariant_to_holdout_labels():
    i, f = _fixtures()
    panel = build_aggregate_panel(i, f)
    first, audit = evaluate_aggregate(panel, holdout="2008-01-01", first_validation_year=2007)
    assert (audit.latest_training_target_end < audit.fit_cutoff).all()
    assert (audit.latest_training_target_end < audit.earliest_test_signal).all()
    holdout = audit.loc[audit.phase.eq("frozen_holdout")]
    assert len(holdout) == 1
    modified = panel.copy()
    modified.loc[modified.signal_date.ge("2008-01-01"), "target_vol"] *= 8
    second, _ = evaluate_aggregate(modified, holdout="2008-01-01", first_validation_year=2007)
    cols = ["ridge_base", "ridge_factors"]
    assert np.allclose(first[cols], second[cols])

