"""Frozen exploratory macro augmentation, using only eligible publisher snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from macro_vintage_audit import FEATURES, SPECS, obtain_workbook, read_workbook, select_asof
from public_factor_demo import (
    BASE, EXTRA, HOLDOUT, INDUSTRIES, SOURCES, build_aggregate_panel,
    evaluate_aggregate, parse_daily, validate_sample, verified_archive,
)

MACRO = [f.name for f in FEATURES]
CONTROL = BASE + EXTRA
KEY = ["asset", "signal_date"]
FIXED_SEED = 20261209
BLOCK = 6
REPS = 5000
PROTOCOL_SHA256 = "2522204e5626aabf9a8fbbfdbb8c76ddc4a88625c50d3a81bfbe91ff42f225a6"


def attach_macro(panel: pd.DataFrame, tables):
    if panel.duplicated(KEY).any() or any(c in panel for c in MACRO):
        raise ValueError("duplicate origin or existing macro feature")
    audit = []
    for origin in sorted(panel.signal_date.unique()):
        signal = pd.Timestamp(origin).date()
        for feat in FEATURES:
            row = select_asof(tables[feat.series], feat, signal)
            if row["feature_status"] != "available":
                raise ValueError("macro feature unavailable; do not alter common rows")
            if not row["observation_end"] <= row["source_available_on"] < row["signal_date"]:
                raise ValueError("macro availability violation")
            if not np.isfinite(row["feature_value"]):
                raise ValueError("nonfinite macro feature")
            audit.append(row)
    audit = pd.DataFrame(audit)
    wide = audit.pivot(index="signal_date", columns="feature", values="feature_value")
    wide.index = pd.to_datetime(wide.index)
    wide = wide.reset_index()
    joined = panel.merge(wide, on="signal_date", how="left", validate="many_to_one", sort=False)
    if not joined[KEY].equals(panel[KEY].reset_index(drop=True)):
        raise AssertionError("common rows changed")
    if not np.isfinite(joined[CONTROL + MACRO]).all().all():
        raise ValueError("nonfinite common features")
    return joined, audit


def predict_frozen(panel, cutoff=HOLDOUT):
    cutoff = pd.Timestamp(cutoff)
    if panel.duplicated(KEY).any() or any(c.startswith("retrospective") for c in panel):
        raise ValueError("duplicate origin or retrospective columns")
    if not ((panel.feature_end < panel.signal_date) & (panel.signal_date < panel.target_start)
            & (panel.target_start <= panel.target_end)).all():
        raise ValueError("feature and target chronology violated")
    train = panel.loc[panel.signal_date.lt(cutoff) & panel.target_end.lt(cutoff)]
    test = panel.loc[panel.signal_date.ge(cutoff)]
    if train.signal_month.nunique() < 60 or test.empty:
        raise ValueError("insufficient fixed train or holdout origins")
    info = {"train_rows": len(train), "train_months": train.signal_month.nunique(),
            "holdout_rows": len(test), "holdout_months": test.signal_month.nunique(),
            "first_train_signal": str(train.signal_date.min().date()),
            "latest_train_target_end": str(train.target_end.max().date()),
            "first_holdout_signal": str(test.signal_date.min().date()),
            "last_holdout_signal": str(test.signal_date.max().date()),
            "last_holdout_target_end": str(test.target_end.max().date()),
            "fit_cutoff": str(cutoff.date())}
    out = test[["asset", "signal_month", "feature_end", "signal_date", "target_start",
                "target_end", "target_vol"]].copy()
    for name, cols in (("baseline", CONTROL), ("augmented", CONTROL + MACRO)):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[cols], train.target_vol)
        out[name] = np.maximum(0, model.predict(test[cols]))
    return out, info


def loss_effect(pred):
    if pred.empty or not np.isfinite(pred[["target_vol", "baseline", "augmented"]]).all().all():
        raise ValueError("missing or nonfinite outcome/prediction")
    out = {}
    eb = pred.baseline.to_numpy() - pred.target_vol.to_numpy()
    ea = pred.augmented.to_numpy() - pred.target_vol.to_numpy()
    for metric, b, a in [
        ("mae", np.mean(np.abs(eb)), np.mean(np.abs(ea))),
        ("rmse", np.sqrt(np.mean(eb**2)), np.sqrt(np.mean(ea**2))),
    ]:
        out[metric] = {"baseline": float(b), "augmented": float(a),
                       "augmented_minus_baseline": float(a-b),
                       "relative_change_pct": float(100*(a-b)/b) if b else None}
    return out


def monthly_bootstrap(pred, *, block=BLOCK, reps=REPS, seed=FIXED_SEED):
    if pred.duplicated(KEY).any() or not block >= 1 or reps < 1:
        raise ValueError("invalid bootstrap configuration")
    frame = pred.copy()
    eb, ea = frame.baseline - frame.target_vol, frame.augmented - frame.target_vol
    frame = frame.assign(ba=eb.abs(), aa=ea.abs(), bs=eb**2, ass=ea**2)
    groups = frame.groupby("signal_month", sort=True)
    if any(set(g.asset) != set(INDUSTRIES) or len(g) != len(INDUSTRIES) for _, g in groups):
        raise ValueError("incomplete industry month")
    stats = groups[["ba", "aa", "bs", "ass"]].mean()
    periods = pd.PeriodIndex(stats.index, freq="M")
    n = len(stats)
    if n < block or not periods.equals(pd.period_range(periods[0], periods[-1], freq="M")):
        raise ValueError("incomplete calendar or too short for blocks")
    vals = stats.to_numpy()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, (n+block-1)//block))
    # Resampled blocks preserve all ten industries; no circular wrapping.
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    means = vals[index].mean(axis=1)
    differences = {"mae": means[:, 1] - means[:, 0],
                   "rmse": np.sqrt(means[:, 3]) - np.sqrt(means[:, 2])}
    return {k: [float(x) for x in np.quantile(v, [.025, .975])]
            for k, v in differences.items()}


def run(industry_dir, macro_dir, output, download=False):
    protocol = Path(__file__).with_name("MACRO_AUGMENTATION_PROTOCOL.md")
    if hashlib.sha256(protocol.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("frozen protocol changed")
    raw = {k: parse_daily(verified_archive(k, industry_dir, download), k) for k in SOURCES}
    industry, factor = validate_sample(raw["industry"], raw["factors"])
    panel = build_aggregate_panel(industry, factor)
    tables = {s.code: read_workbook(s, obtain_workbook(s, macro_dir, download)) for s in SPECS}
    joined, availability = attach_macro(panel, tables)
    pred, info = predict_frozen(joined)
    original, _ = evaluate_aggregate(panel)
    original = original.loc[original.phase.eq("frozen_holdout")]
    if not original[KEY].reset_index(drop=True).equals(pred[KEY].reset_index(drop=True)):
        raise AssertionError("baseline holdout keys changed")
    maxdiff = float(np.max(np.abs(original.ridge_factors.to_numpy() - pred.baseline.to_numpy())))
    if maxdiff > 1e-12:
        raise AssertionError("published baseline reconstruction changed")
    # Independent check: mutating holdout target values cannot affect either fit.
    mutated = joined.copy()
    mutated.loc[mutated.signal_date.ge(pd.Timestamp(HOLDOUT)), "target_vol"] += 10
    altered, _ = predict_frozen(mutated)
    if not np.array_equal(altered[["baseline", "augmented"]], pred[["baseline", "augmented"]]):
        raise AssertionError("holdout target leaked into predictions")
    results = {"protocol_sha256": PROTOCOL_SHA256, "training_and_holdout": info,
               "baseline_max_abs_prediction_difference": maxdiff,
               "holdout_target_mutation_invariant": True,
               "common_rows": len(joined), "macro_audit_rows": len(availability),
               "features": {"baseline": CONTROL, "augmented_extra": MACRO},
               "metrics": loss_effect(pred),
               "absolute_difference_95pct_descriptive_interval": monthly_bootstrap(pred),
               "bootstrap": {"method": "noncircular moving blocks of signal months", "block_months": BLOCK,
                             "resamples": REPS, "seed": FIXED_SEED},
               "by_signal_year": {str(y): {"n": len(g), **loss_effect(g)}
                                  for y, g in pred.groupby(pred.signal_date.dt.year)},
               "limitations": ["existing holdout baseline already seen; exploratory, not independent",
                               "aggregate industry and reconstructed macro data; not individual securities",
                               "macro availability uses conservative date conventions; no intraday certification",
                               "no performance claim about trading, alpha or portfolio returns"]}
    output.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output/"paired_predictions.csv", index=False)
    availability.to_csv(output/"macro_availability_audit.csv", index=False)
    (output/"macro_augmentation_results.json").write_text(json.dumps(results, indent=2, sort_keys=True)+"\n")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry-dir", type=Path, default=Path("public_demo_data"))
    parser.add_argument("--macro-dir", type=Path, default=Path("data/macro_vintages"))
    parser.add_argument("--output", type=Path, default=Path("results_macro_augmentation"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.industry_dir, args.macro_dir, args.output, args.download), indent=2))


if __name__ == "__main__":
    main()

