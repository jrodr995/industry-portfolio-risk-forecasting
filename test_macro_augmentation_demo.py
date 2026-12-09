"""Synthetic safeguards for the exploratory fixed comparison."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from macro_augmentation_demo import (
    CONTROL, MACRO, attach_macro, loss_effect, monthly_bootstrap, predict_frozen,
)
from macro_vintage_audit import SPECS, parse_rows, observation_label, vintage_label, vintage_available_on
from public_factor_demo import INDUSTRIES


def tables():
    out = {}
    for original in SPECS:
        first = "1998Q1" if original.obs_freq == "Q-DEC" else "1998-01"
        start = "1999Q4" if original.vintage_freq == "Q-DEC" else "1999-12"
        spec = replace(original, first_observation=first, first_vintage=start)
        obs = pd.period_range(first, "2000-06", freq=spec.obs_freq)
        vintages = pd.period_range(start, "2000-06", freq=spec.vintage_freq)
        rows = [["DATE", *[vintage_label(spec, v) for v in vintages]]]
        for i, p in enumerate(obs):
            rows.append([observation_label(spec, p), *[
                3 + i*.1 + j*.01 if p.end_time.date() <= vintage_available_on(spec, v)
                else "#N/A" for j, v in enumerate(vintages)
            ]])
        out[spec.code] = parse_rows(spec, rows)
    return out


def test_actual_origin_availability_and_future_mutation():
    p = pd.DataFrame({"asset": INDUSTRIES, "signal_date": pd.Timestamp("2000-03-30"),
                      **{name: np.ones(10) for name in CONTROL}})
    t = tables()
    joined, audit = attach_macro(p, t)
    assert len(joined) == len(p)
    assert (audit.source_available_on < "2000-03-30").all()
    assert (audit.observation_end <= audit.source_available_on).all()
    assert set(audit.query("series != 'RUC'").source_available_on) == {"2000-02-29"}
    assert set(audit.query("series == 'RUC'").source_available_on) == {"2000-02-15"}
    changed = {}
    for key, table in t.items():
        modified = table.values.copy()
        future = table.availability_dates >= np.datetime64("2000-03-30")
        modified[:, future] *= 2
        changed[key] = replace(table, values=modified)
    changed_joined, changed_audit = attach_macro(p, changed)
    pd.testing.assert_frame_equal(joined, changed_joined)
    pd.testing.assert_frame_equal(audit, changed_audit)


def test_missing_vintage_fails_closed_and_no_duplicate_origins():
    p = pd.DataFrame({"asset": INDUSTRIES, "signal_date": pd.Timestamp("1999-01-01"),
                      **{name: np.ones(10) for name in CONTROL}})
    with pytest.raises(ValueError, match="unavailable"):
        attach_macro(p, tables())
    with pytest.raises(ValueError, match="duplicate"):
        attach_macro(pd.concat([p,p]), tables())


def synthetic_panel():
    rng = np.random.default_rng(7)
    rows = []
    for period in pd.period_range("2010-01", "2018-12", freq="M"):
        for asset in INDUSTRIES:
            row = {"asset": asset, "signal_month": str(period),
                   "signal_date": period.end_time.normalize(),
                   "feature_end": (period-1).end_time.normalize(),
                   "target_start": (period+1).start_time.normalize(),
                   "target_end": (period+1).end_time.normalize(),
                   "target_vol": rng.uniform(.1,.5)}
            row.update({f: rng.random() for f in CONTROL + MACRO})
            rows.append(row)
    return pd.DataFrame(rows)


def test_holdout_target_and_purge_mutation_no_fit_leakage():
    panel = synthetic_panel()
    p, audit = predict_frozen(panel)
    assert audit["latest_train_target_end"] == "2017-12-31"
    assert audit["holdout_rows"] == 120
    changed = panel.copy()
    changed.loc[changed.target_end.ge(pd.Timestamp("2018-01-01")), "target_vol"] += 100
    altered, _ = predict_frozen(changed)
    pd.testing.assert_frame_equal(p[["baseline","augmented"]], altered[["baseline","augmented"]])
    with pytest.raises(ValueError, match="retrospective"):
        predict_frozen(panel.assign(retrospective_value=0))
    with pytest.raises(ValueError, match="chronology"):
        predict_frozen(panel.assign(target_start=panel.signal_date))


def test_bootstrap_month_blocks_and_paired_sign():
    p, _ = predict_frozen(synthetic_panel())
    p["baseline"] = p.target_vol + .1
    p["augmented"] = p.target_vol + .2
    for v in loss_effect(p).values():
        assert v["augmented_minus_baseline"] == pytest.approx(.1)
    boot = monthly_bootstrap(p, reps=50)
    for interval in boot.values():
        assert interval == pytest.approx([.1, .1])
    assert boot == monthly_bootstrap(p, reps=50)
    with pytest.raises(ValueError, match="incomplete industry"):
        monthly_bootstrap(p.iloc[1:], reps=50)
    with pytest.raises(ValueError, match="calendar"):
        monthly_bootstrap(p.loc[p.signal_month.ne("2018-06")], reps=50)

