import numpy as np
import pandas as pd
import pytest
from experiment import synthetic_inputs, build_panel, evaluate, metrics, BASE_FEATURES

@pytest.fixture(scope="module")
def inputs():
    daily, releases = synthetic_inputs(seed=7, n_assets=6)
    return daily[daily.date.between("2018-01-01", "2021-12-31")], releases

def test_duplicates_rejected(inputs):
    daily, releases = inputs
    bad = pd.concat([daily, daily.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        build_panel(bad, releases)

def test_target_is_following_month(inputs):
    daily, releases = inputs
    p = build_panel(daily, releases)
    row = p.iloc[0]
    target_period = row.month + 1
    target = daily[(daily.asset == row.asset) & (daily.date.dt.to_period("M") == target_period)]
    assert row.target_end == target.date.max()
    assert row.target_vol == pytest.approx(target.ret.std(ddof=0) * np.sqrt(252))
    assert (p.target_end > p.signal_date).all()

def test_release_available_strictly_before_signal(inputs):
    daily, releases = inputs
    p = build_panel(daily, releases)
    row = p.iloc[0]
    # A release on the signal date is not usable under the conservative date-only policy.
    extra = pd.DataFrame({"asset": [row.asset], "published_at": [row.signal_date],
                          "emissions_intensity": [999.0]})
    revised = build_panel(daily, pd.concat([releases, extra], ignore_index=True))
    q = revised[(revised.asset == row.asset) & (revised.signal_date == row.signal_date)].iloc[0]
    assert q.emissions_intensity == pytest.approx(row.emissions_intensity)
    assert (revised.published_at.isna() | (revised.published_at < revised.signal_date)).all()

def test_future_returns_do_not_change_past_features(inputs):
    daily, releases = inputs
    cutoff = pd.Timestamp("2020-01-31")
    p = build_panel(daily, releases)
    changed = daily.copy()
    changed.loc[changed.date > cutoff, "ret"] *= 2.0
    q = build_panel(changed, releases)
    key = ["asset", "signal_date", *BASE_FEATURES]
    a = p[p.signal_date <= cutoff][key].reset_index(drop=True)
    b = q[q.signal_date <= cutoff][key].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)

def test_walk_forward_is_purged_and_holdout_frozen(inputs):
    daily, releases = inputs
    p = build_panel(daily, releases)
    pred, audit = evaluate(p, holdout_start="2021-01-01", min_train_months=12)
    assert (audit.latest_train_target_end < audit.earliest_test_signal).all()
    assert not pred.duplicated(["asset", "signal_date"]).any()
    final = pred[pred.phase == "frozen_holdout"]
    assert final.train_cutoff.nunique() == 1
    assert final.train_cutoff.eq(pd.Timestamp("2021-01-01")).all()
    assert final.signal_date.min() >= pd.Timestamp("2021-01-01")
    report = metrics(pred)
    assert np.isfinite(report.mae).all()
    assert np.isfinite(report.rmse).all()
    assert len(report[report.sector == "ALL"]) == 10

def test_deterministic_fixture():
    a, b = synthetic_inputs(seed=42, n_assets=2)
    c, d = synthetic_inputs(seed=42, n_assets=2)
    pd.testing.assert_frame_equal(a, c)
    pd.testing.assert_frame_equal(b, d)


def test_total_loss_is_valid_but_below_minus_one_is_not(inputs):
    daily, releases = inputs
    valid = daily.copy()
    valid.loc[valid.index[0], "ret"] = -1.0
    assert not build_panel(valid, releases).empty
    invalid = valid.copy()
    invalid.loc[invalid.index[0], "ret"] = -1.01
    with pytest.raises(ValueError, match="invalid decimal"):
        build_panel(invalid, releases)

