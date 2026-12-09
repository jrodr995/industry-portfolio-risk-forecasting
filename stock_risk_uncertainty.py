"""Dependence-aware, paired uncertainty audit of fixed stock risk holdout forecasts.

No fitting choices are changed. The holdout forecasts are rebuilt using the
existing benchmark's frozen specification and verified against its saved results.
This is a retrospective robustness analysis, not a new out-of-sample trial.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stock_risk_demo import COLS, REVISION, panel

MODEL_NAMES = ("persistence", "ridge_vol", "ridge_characteristics")
PAIRS = (
    ("ridge_vol", "persistence"),
    ("ridge_characteristics", "persistence"),
    ("ridge_characteristics", "ridge_vol"),
)
METRIC_NAMES = ("mae", "rmse")
BLOCK_MONTHS = (6, 3, 12)
DRAWS = 10_000
SEED = 20261209
CUTOFF = pd.Period("2018-01")
PROTOCOL = {
    "purpose": "retrospective sensitivity analysis, fixed prior to follow-up bootstrap; not original preregistration",
    "resampling": "paired circular moving blocks of complete consecutive target-calendar months; retain all matched securities within each draw's selected months",
    "block_lengths_months": list(BLOCK_MONTHS),
    "primary_block_length_months": BLOCK_MONTHS[0],
    "replicates": DRAWS,
    "base_seed": SEED,
    "random_seed_each_length": "base_seed + block_length",
    "interval": "95% paired percentile bootstrap; descriptive, unadjusted intervals",
    "estimands": {
        "pooled": "sum observation losses divided by total observations, RMSE is square root of pooled squared loss",
        "equal_month": "average month-specific MAE and MSE with equal calendar-month weights, RMSE is square root of average monthly MSE",
    },
    "loss_difference": "model loss minus comparator loss; negative is favorable",
    "relative_difference_pct": "100 * (model loss / comparator loss - 1); negative is favorable",
    "regime": "high if current origin month's cross-sectional median observed RealizedVol exceeds pre-2018 training-origin monthly median threshold; otherwise low_or_equal; descriptive, not a trade rule",
    "year_group": "target calendar year, including the partial first holdout year",
    "fitting": "unchanged fixed ridge, pre-2018 label cutoff; no refit within holdout or bootstrap",
}


def frozen_predictions(raw: pd.DataFrame):
    """Exactly reconstruct existing benchmark forecasts; no new feature or fit setting."""
    p = panel(raw)
    observed = p.RealizedVol.notna()
    eligible = p.loc[observed & p.month.ge(CUTOFF) & p.target_month.le(p.month.max())]
    # Match original benchmark sample and purge rules.
    usable = p.loc[observed & p.target.notna()].copy()
    train = usable.loc[usable.target_month.lt(CUTOFF)]
    test = usable.loc[usable.month.ge(CUTOFF)].copy()
    if train.empty or test.empty:
        raise ValueError("empty train or holdout")
    if train.target_month.max() >= CUTOFF or test.month.min() < CUTOFF:
        raise ValueError("frozen boundary violated")
    test["persistence"] = test.RealizedVol
    for name, cols in (
        ("ridge_vol", ["RealizedVol"]),
        ("ridge_characteristics", ["RealizedVol", "IdioVol3F", "BM"]),
    ):
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0),
        )
        model.fit(train[cols], train.target)
        test[name] = np.maximum(model.predict(test[cols]), 0)
    # Prior-to-target regime from origin-only information, using all currently
    # observed origin volatilities (including those without an eventual target).
    origin_medians = p.loc[observed].groupby("month").RealizedVol.median()
    training_origin_medians = origin_medians.loc[origin_medians.index < CUTOFF - 1]
    if training_origin_medians.empty:
        raise ValueError("no training-only regime calibration months")
    threshold = float(training_origin_medians.median())
    if not np.isfinite(threshold):
        raise ValueError("invalid training-only regime threshold")
    test["origin_cross_section_median"] = test.month.map(origin_medians)
    test["origin_regime"] = np.where(
        test.origin_cross_section_median.gt(threshold), "high", "low_or_equal"
    )
    names = ["permno", "month", "target_month", "target", *MODEL_NAMES, "origin_regime"]
    pred = test[names].copy()
    if pred.duplicated(["permno", "target_month"]).any():
        raise ValueError("duplicate matched security-target-month")
    vals = pred[["target", *MODEL_NAMES]].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0).any():
        raise ValueError("invalid frozen holdout target/prediction")
    counts = {
        "source_revision": REVISION, "raw_rows": len(raw),
        "train_rows": len(train), "test_rows": len(pred),
        "test_securities": int(pred.permno.nunique()),
        "first_test_target": str(pred.target_month.min()),
        "last_test_target": str(pred.target_month.max()),
        "holdout_eligible_origins": len(eligible),
        "holdout_missing_next_month": int(eligible.target.isna().sum()),
    }
    regime_calibration = {
        "threshold": threshold, "origin_month_count": len(training_origin_medians),
        "first_origin_month": str(training_origin_medians.index.min()),
        "last_origin_month": str(training_origin_medians.index.max()),
    }
    return pred, counts, regime_calibration


def validate_reference(pred: pd.DataFrame, counts: dict, reference: dict):
    """Verify reconstructed forecasts' reported sample and loss metrics; fail closed."""
    for key, val in counts.items():
        if reference.get(key) != val:
            raise ValueError(f"published reference mismatch: {key}")
    def check_errors(frame, metrics):
        for name in MODEL_NAMES:
            error = frame[name] - frame.target
            actual = {"mae": float(error.abs().mean()), "rmse": float(np.sqrt((error**2).mean()))}
            for metric in METRIC_NAMES:
                if not np.isclose(actual[metric], metrics[name][metric], rtol=1e-9, atol=1e-12):
                    raise ValueError(f"published reference mismatch: {name}/{metric}")
    check_errors(pred, reference["metrics"])
    actual_years = {str(year) for year in pred.target_month.dt.year.unique()}
    if actual_years != set(reference["by_target_year"]):
        raise ValueError("published reference mismatch: target years")
    for year, group in pred.groupby(pred.target_month.dt.year):
        check_errors(group, reference["by_target_year"][str(year)])


def month_loss_table(pred: pd.DataFrame) -> pd.DataFrame:
    """Compress only sufficient paired losses and counts, never sample individual stocks."""
    if pred.empty or pred.duplicated(["permno", "target_month"]).any():
        raise ValueError("empty or duplicated prediction keys")
    if not pred.target_month.eq(pred.month + 1).all():
        raise ValueError("non-next-calendar-month target")
    x = pred[["target_month", "origin_regime"]].copy()
    for name in MODEL_NAMES:
        err = pred[name].to_numpy(dtype=float) - pred.target.to_numpy(dtype=float)
        if not np.isfinite(err).all():
            raise ValueError("non-finite matched prediction or target")
        x[f"{name}_a"] = np.abs(err)
        x[f"{name}_s"] = err**2
    if not np.isfinite(x.iloc[:, 2:]).all().all():
        raise ValueError("non-finite paired loss")
    regs = x.groupby("target_month").origin_regime.nunique()
    if regs.ne(1).any():
        raise ValueError("regime must be identical within each target month")
    group = x.groupby("target_month", sort=True)
    sums = group[[f"{n}_{suffix}" for n in MODEL_NAMES for suffix in ("a", "s")]].sum()
    sums["n"] = group.size()
    sums["origin_regime"] = group.origin_regime.first()
    expected = pd.period_range(sums.index.min(), sums.index.max(), freq="M")
    if not sums.index.equals(expected):
        raise ValueError("missing calendar month in paired holdout")
    return sums


def circular_moving_block_indices(n_months: int, block_len: int, draws: int, seed: int):
    """Paired circular-block draws of n months; every month equally likely at each position."""
    if not (1 <= block_len <= n_months) or draws < 1:
        raise ValueError("invalid block length or replicate count")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_months, size=(draws, math.ceil(n_months / block_len)))
    return ((starts[..., None] + np.arange(block_len)) % n_months).reshape(draws, -1)[:, :n_months]


def loss_arrays(table: pd.DataFrame, weighting: str):
    n = table.n.to_numpy(dtype=float)
    if len(n) == 0 or not np.isfinite(n).all() or (n <= 0).any():
        raise ValueError("invalid month counts")
    absolute = table[[f"{name}_a" for name in MODEL_NAMES]].to_numpy(dtype=float)
    squared = table[[f"{name}_s" for name in MODEL_NAMES]].to_numpy(dtype=float)
    if not np.isfinite(absolute).all() or not np.isfinite(squared).all() or (absolute < 0).any() or (squared < 0).any():
        raise ValueError("invalid loss sums")
    if weighting == "equal_month":
        return absolute / n[:, None], squared / n[:, None], np.ones_like(n)
    if weighting == "pooled":
        return absolute, squared, n
    raise ValueError("unknown estimand weighting")


def aggregate_metrics(table: pd.DataFrame, weighting: str):
    absolute, squared, weights = loss_arrays(table, weighting)
    return np.stack((absolute.sum(axis=0) / weights.sum(), np.sqrt(squared.sum(axis=0) / weights.sum())), axis=-1)


def bootstrap_metrics(table: pd.DataFrame, weighting: str, idx: np.ndarray):
    absolute, squared, weights = loss_arrays(table, weighting)
    if idx.ndim != 2 or idx.shape[1] != len(table) or idx.min() < 0 or idx.max() >= len(table):
        raise ValueError("invalid paired month index matrix")
    denominator = weights[idx].sum(axis=1)[:, None]
    mae = absolute[idx].sum(axis=1) / denominator
    rmse = np.sqrt(squared[idx].sum(axis=1) / denominator)
    return np.stack((mae, rmse), axis=-1)


def absolute_relative(model, comparator):
    diff = model - comparator
    # Relative comparison is not defined when the comparator had zero error.
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(comparator > 0, 100.0 * (model / comparator - 1), np.nan)
    return diff, rel


def comparison_summary(point: np.ndarray, replicates: np.ndarray | None = None):
    result = {}
    for model, comparator in PAIRS:
        m, c = MODEL_NAMES.index(model), MODEL_NAMES.index(comparator)
        comparison = {}
        for k, metric in enumerate(METRIC_NAMES):
            diff, rel = absolute_relative(point[m, k], point[c, k])
            obj = {
                "model_error": float(point[m, k]),
                "comparator_error": float(point[c, k]),
                "absolute_difference": float(diff),
                "relative_difference_pct": float(rel) if np.isfinite(rel) else None,
            }
            if replicates is not None:
                abs_draws, rel_draws = absolute_relative(replicates[:, m, k], replicates[:, c, k])
                obj["absolute_difference_ci95"] = [float(v) for v in np.quantile(abs_draws, (.025, .975))]
                obj["relative_difference_pct_ci95"] = (
                    [float(v) for v in np.quantile(rel_draws, (.025, .975))]
                    if np.isfinite(rel_draws).all() else None
                )
            comparison[metric] = obj
        result[f"{model}_minus_{comparator}"] = comparison
    return result


def descriptive_slice(table: pd.DataFrame):
    return {
        "target_months": int(len(table)), "security_month_observations": int(table.n.sum()),
        "pooled": comparison_summary(aggregate_metrics(table, "pooled")),
        "equal_month": comparison_summary(aggregate_metrics(table, "equal_month")),
    }


def audit_uncertainty(pred: pd.DataFrame):
    table = month_loss_table(pred)
    if len(table) < max(BLOCK_MONTHS):
        raise ValueError("insufficient contiguous target months for fixed sensitivity plan")
    points = {w: aggregate_metrics(table, w) for w in ("pooled", "equal_month")}
    blocks = {}
    for block in BLOCK_MONTHS:
        idx = circular_moving_block_indices(len(table), block, DRAWS, SEED + block)
        blocks[str(block)] = {
            w: comparison_summary(points[w], bootstrap_metrics(table, w, idx))
            for w in points
        }
    return {
        "protocol": PROTOCOL,
        "target_months": len(table),
        "monthly_observation_count_min": int(table.n.min()),
        "monthly_observation_count_max": int(table.n.max()),
        "bootstrap": blocks,
        "by_target_year": {
            str(year): descriptive_slice(group) for year, group in table.groupby(table.index.year)
        },
        "by_origin_regime": {
            str(regime): descriptive_slice(group) for regime, group in table.groupby("origin_regime")
        },
    }


def sha256(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Existing five-column cache produced by stock_risk_demo.py")
    parser.add_argument("--reference", type=Path, required=True, help="Existing published benchmark results from the same cache")
    parser.add_argument("--output", type=Path, default=Path("results_stock_uncertainty/uncertainty.json"))
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    raw = pd.read_parquet(args.cache, columns=COLS)
    prediction, counts, calibration = frozen_predictions(raw)
    validate_reference(prediction, counts, reference)
    audit = audit_uncertainty(prediction)
    result = {
        "frozen_benchmark_reference_verified": True,
        "reference_sha256": sha256(args.reference),
        "selected_cache_sha256": sha256(args.cache),
        "counts": counts,
        "training_only_regime_calibration": calibration,
        **audit,
        "limitations": [
            "conditional on fitted models and matched source observations; training fit uncertainty is not resampled",
            "retrospective compiled predictor revision, not audited contemporaneous data release or survivorship certification",
            "rows lacking a next-month observed target excluded; results conditional on matched pairs, not delisting-complete market coverage",
            "calendar-month blocks retain cross-sectional dependence and adjacent-month variation but cannot capture arbitrary long-memory or retraining uncertainty; circular wrap joins end to start artificially",
            "intervals are descriptive unadjusted percentile intervals, not formal multi-comparison corrected tests; follow-up after observing the original headline results",
            "no model tuning, new holdout selection, alpha, ESG effect, profitability, causal or live performance claim",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "threshold": calibration, "target_months": result["target_months"],
                      "primary_6_month_pooled": audit["bootstrap"]["6"]["pooled"]}, indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

