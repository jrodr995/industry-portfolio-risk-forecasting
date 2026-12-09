"""Offline synthetic fixtures for the paired calendar-month uncertainty audit."""
import copy

import numpy as np
import pandas as pd
import pytest

from stock_risk_demo import COLS, evaluate
from stock_risk_uncertainty import (
    MODEL_NAMES, aggregate_metrics, bootstrap_metrics, circular_moving_block_indices,
    comparison_summary, frozen_predictions, month_loss_table, validate_reference,
)


def _loss_table():
    # Two months of unequal cross-sectional counts.
    # Persistence errors (1) and (3,3,3); alternative errors are half those.
    return pd.DataFrame({
        "n": [1,3],
        "persistence_a": [1.,9.], "persistence_s": [1.,27.],
        "ridge_vol_a": [.5,4.5], "ridge_vol_s": [.25,6.75],
        "ridge_characteristics_a": [.25,2.25], "ridge_characteristics_s": [.0625,1.6875],
    }, index=pd.period_range("2018-02","2018-03",freq="M"))


def test_distinct_pooled_and_equal_month_estimands():
    t = _loss_table()
    pooled = aggregate_metrics(t,"pooled")
    equal = aggregate_metrics(t,"equal_month")
    assert pooled[0,0] == pytest.approx(2.5)
    assert pooled[0,1] == pytest.approx(np.sqrt(7))
    assert equal[0,0] == pytest.approx(2)
    assert equal[0,1] == pytest.approx(np.sqrt(5))
    assert pooled[1,0] == pytest.approx(pooled[0,0]/2)
    assert equal[2,1] == pytest.approx(equal[0,1]/4)


def test_block_indices_deterministic_and_contiguous_with_wrap():
    idx = circular_moving_block_indices(11, 3, 25, 12)
    assert idx.shape == (25,11)
    assert np.array_equal(idx,circular_moving_block_indices(11,3,25,12))
    assert ((idx >= 0) & (idx < 11)).all()
    for start in range(0,11,3):
        block = idx[:,start:start+3]
        assert np.all((np.diff(block,axis=1) % 11) == 1)
    with pytest.raises(ValueError,match="invalid block"):
        circular_moving_block_indices(11,12,25,12)


def test_paired_bootstrap_repeats_whole_month_losses_and_comparisons():
    table = _loss_table()
    # First draw repeats month 0, second month 1, third mixes both.
    idx = np.array([[0,0],[1,1],[0,1]])
    draws = bootstrap_metrics(table,"pooled",idx)
    assert draws[:,0,0] == pytest.approx([1,3,2.5])
    assert draws[:,0,1] == pytest.approx([1,3,np.sqrt(7)])
    assert draws[:,1,:] == pytest.approx(draws[:,0,:]/2)
    comp = comparison_summary(aggregate_metrics(table,"pooled"),draws)
    contrast = comp["ridge_vol_minus_persistence"]
    assert contrast["mae"]["relative_difference_pct_ci95"] == pytest.approx([-50,-50])
    assert contrast["rmse"]["relative_difference_pct_ci95"] == pytest.approx([-50,-50])
    assert contrast["mae"]["absolute_difference"] < 0


def _predictions():
    return pd.DataFrame({
        "permno": [1,2,1],
        "month": pd.PeriodIndex(["2018-01","2018-01","2018-02"],freq="M"),
        "target_month": pd.PeriodIndex(["2018-02","2018-02","2018-03"],freq="M"),
        "target": [.1,.3,.2], "persistence": [.2,.1,.1],
        "ridge_vol": [.15,.2,.2], "ridge_characteristics": [.12,.28,.2],
        "origin_regime": ["low_or_equal","low_or_equal","high"],
    })


def test_month_loss_table_matches_security_rows():
    p = _predictions()
    t = month_loss_table(p)
    assert t.n.tolist() == [2,1]
    assert t.index.tolist() == list(pd.period_range("2018-02","2018-03",freq="M"))
    assert t.loc["2018-02","persistence_a"] == pytest.approx(.3)
    assert t.loc["2018-02","persistence_s"] == pytest.approx(.05)
    assert t.loc["2018-03","ridge_characteristics_s"] == pytest.approx(0)


def test_month_loss_validation_rejects_duplicates_gaps_and_regime_mismatch():
    p = _predictions()
    with pytest.raises(ValueError,match="duplicated"):
        month_loss_table(pd.concat([p,p.iloc[[0]]],ignore_index=True))
    wrong = p.copy()
    wrong.loc[1,"origin_regime"] = "high"
    with pytest.raises(ValueError,match="identical within"):
        month_loss_table(wrong)
    gap = p.copy()
    gap.loc[2,"month"] += 1
    gap.loc[2,"target_month"] += 1
    with pytest.raises(ValueError,match="missing calendar month"):
        month_loss_table(gap)
    wrong = p.copy()
    wrong.loc[2,"target_month"] += 1
    with pytest.raises(ValueError,match="non-next"):
        month_loss_table(wrong)


def _raw():
    # Multiple observed securities and consecutive calendar months. These are
    # fabricated test inputs, not actual market or source data.
    rows = []
    for i, month in enumerate(pd.period_range("2016-01","2019-01",freq="M")):
        for j in (1,2,3):
            value=.1+.003*i+.02*j
            rows.append([j,int(month.strftime("%Y%m")),value,value/2,float(j)])
    return pd.DataFrame(rows,columns=COLS)


def test_frozen_reconstruction_matches_existing_benchmark_and_year_metrics():
    raw = _raw()
    reference = evaluate(raw)
    pred, counts, calibration = frozen_predictions(raw)
    validate_reference(pred,counts,reference)
    assert calibration["last_origin_month"] == "2017-11"
    assert counts["first_test_target"] == "2018-02"
    assert pred.month.min() == pd.Period("2018-01")
    wrong = copy.deepcopy(reference)
    wrong["metrics"]["persistence"]["mae"] += .1
    with pytest.raises(ValueError,match="published reference mismatch"):
        validate_reference(pred,counts,wrong)
    wrong = copy.deepcopy(reference)
    wrong["test_rows"] += 1
    with pytest.raises(ValueError,match="test_rows"):
        validate_reference(pred,counts,wrong)


def test_last_target_perturbation_does_not_change_predictions_or_regime_threshold():
    raw = _raw()
    orig, counts, calibration = frozen_predictions(raw)
    changed = raw.copy()
    changed.loc[changed.yyyymm.eq(201901),"RealizedVol"] *= 4
    new, new_counts, new_calibration = frozen_predictions(changed)
    assert counts == new_counts
    assert calibration == new_calibration
    assert np.allclose(orig[list(MODEL_NAMES)],new[list(MODEL_NAMES)])
    assert not np.allclose(orig.target,new.target)
    assert orig.origin_regime.tolist() == new.origin_regime.tolist()


def test_zero_comparator_relative_loss_is_explicitly_undefined():
    point = np.array([[0.,0.],[1.,1.],[2.,2.]])
    draws = np.stack([point,point])
    summary = comparison_summary(point,draws)["ridge_vol_minus_persistence"]
    assert summary["mae"]["relative_difference_pct"] is None
    assert summary["mae"]["relative_difference_pct_ci95"] is None
    assert summary["mae"]["absolute_difference"] == pytest.approx(1.)

