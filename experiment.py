"""Point-in-time volatility research scaffold. Synthetic data is NOT market evidence."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_FEATURES = ["vol21", "vol63", "mean_return63", "mean_abs21"]
EPA_FEATURES = BASE_FEATURES + ["emissions_intensity"]
ANNUALIZATION = np.sqrt(252)


def synthetic_inputs(seed: int = 42, n_assets: int = 18):
    """A reproducible test fixture with planted relationships; never label it real data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-02", "2024-12-31")
    sectors = ["industrial", "technology", "consumer"]
    regime = np.zeros(len(dates))
    for i in range(1, len(dates)):
        regime[i] = 0.97 * regime[i-1] + rng.normal(0, 0.07)
    common = rng.normal(0, 1, len(dates))
    daily, releases = [], []
    for i in range(n_assets):
        asset = f"SYN{i:03d}"
        sector = sectors[i % len(sectors)]
        emissions = float(rng.lognormal(mean=0.2, sigma=0.7))
        intensity = np.log1p(emissions)
        sigma = 0.007 + 0.004 * intensity + 0.002 * (i % 3)
        returns = sigma * np.exp(np.clip(regime, -0.9, 1.0)) * (
            0.35 * common + np.sqrt(1 - 0.35**2) * rng.normal(size=len(dates))
        )
        daily.append(pd.DataFrame({"asset": asset, "date": dates,
                                   "ret": returns, "sector": sector}))
        # Synthetic annual disclosure, available only after a publication delay.
        for year in range(2014, 2025):
            releases.append({"asset": asset,
                             "published_at": pd.Timestamp(year + 1, 4, 1),
                             "emissions_intensity": intensity + rng.normal(0, 0.03)})
    return pd.concat(daily, ignore_index=True), pd.DataFrame(releases)


def build_panel(returns: pd.DataFrame, disclosures: pd.DataFrame) -> pd.DataFrame:
    """Input contract: unique stable asset/date, decimal daily total returns, known release dates.

    Use an as-of join strictly before the signal date. The target is the annualized
    standard deviation of daily returns in the following calendar month, never
    the same month. The final observed month is excluded conservatively as a target.
    """
    required = {"asset", "date", "ret", "sector"}
    if not required.issubset(returns.columns):
        raise ValueError(f"missing returns columns: {required - set(returns.columns)}")
    required_e = {"asset", "published_at", "emissions_intensity"}
    if not required_e.issubset(disclosures.columns):
        raise ValueError("missing disclosure contract columns")
    r = returns.copy()
    r["date"] = pd.to_datetime(r["date"], errors="raise")
    r["ret"] = pd.to_numeric(r["ret"], errors="raise")
    if r[["asset", "date", "ret", "sector"]].isna().any().any():
        raise ValueError("missing asset/date/ret/sector")
    if r.duplicated(["asset", "date"]).any():
        raise ValueError("duplicate asset/date")
    if not np.isfinite(r["ret"]).all() or (r["ret"] < -1).any():
        raise ValueError("invalid decimal daily returns")
    r = r.sort_values(["asset", "date"]).reset_index(drop=True)
    r["month"] = r["date"].dt.to_period("M")
    r["abs_ret"] = r["ret"].abs()
    g = r.groupby("asset", sort=False)
    r["vol21"] = g["ret"].transform(lambda x: x.rolling(21, min_periods=21).std(ddof=0)) * ANNUALIZATION
    r["vol63"] = g["ret"].transform(lambda x: x.rolling(63, min_periods=63).std(ddof=0)) * ANNUALIZATION
    r["mean_return63"] = g["ret"].transform(lambda x: x.rolling(63, min_periods=63).mean())
    r["mean_abs21"] = g["abs_ret"].transform(lambda x: x.rolling(21, min_periods=21).mean())
    calendar = r.groupby("month")["date"].max().rename("market_last_date")
    signals = r.groupby(["asset", "month"], sort=False).tail(1).copy()
    signals = signals.join(calendar, on="month")
    signals = signals.loc[signals["date"].eq(signals["market_last_date"])].rename(columns={"date": "signal_date"})
    # Require valid baseline history; missing EPA is allowed and modeled explicitly.
    signals = signals.dropna(subset=BASE_FEATURES)
    targets = (r.groupby(["asset", "month"], as_index=False)
               .agg(target_vol=("ret", lambda x: x.std(ddof=0) * ANNUALIZATION),
                    target_end=("date", "max"), target_count=("ret", "size")))
    targets = targets[(targets["target_count"] >= 15) & (targets["month"] < r["month"].max())]
    targets = targets.join(calendar, on="month")
    targets = targets[targets["target_end"].eq(targets["market_last_date"])].drop(columns="market_last_date")
    targets["month"] = targets["month"] - 1
    panel = signals[["asset", "sector", "month", "signal_date", *BASE_FEATURES]].merge(
        targets, on=["asset", "month"], how="inner", validate="one_to_one")
    e = disclosures.copy()
    e["published_at"] = pd.to_datetime(e["published_at"], errors="raise")
    e["emissions_intensity"] = pd.to_numeric(e["emissions_intensity"], errors="raise")
    if e[["asset", "published_at"]].isna().any().any() or e.duplicated(["asset", "published_at"]).any():
        raise ValueError("ambiguous or missing disclosure key")
    if not np.isfinite(e["emissions_intensity"].dropna()).all():
        raise ValueError("non-finite disclosure")
    panel = pd.merge_asof(panel.sort_values(["signal_date", "asset"]),
                          e.sort_values(["published_at", "asset"]),
                          by="asset", left_on="signal_date", right_on="published_at",
                          direction="backward", allow_exact_matches=False)
    # Evidence that no unavailable release was used, including equal-day release.
    assert (panel["published_at"].isna() | (panel["published_at"] < panel["signal_date"])).all()
    assert (panel["target_end"] > panel["signal_date"]).all()
    return panel.reset_index(drop=True)


def _models():
    # Preprocessing is learned within each fit, never across the whole panel.
    return {
        "ridge_base": (BASE_FEATURES, make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                                   StandardScaler(), Ridge(alpha=1.0))),
        "ridge_epa": (EPA_FEATURES, make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                                  StandardScaler(), Ridge(alpha=1.0))),
        "tree_base": (BASE_FEATURES, make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                                  HistGradientBoostingRegressor(max_depth=3, max_iter=80, min_samples_leaf=20, random_state=42))),
        "tree_epa": (EPA_FEATURES, make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                                 HistGradientBoostingRegressor(max_depth=3, max_iter=80, min_samples_leaf=20, random_state=42))),
    }


def evaluate(panel: pd.DataFrame, holdout_start="2023-01-01", min_train_months=36):
    """Expanding monthly pre-holdout folds and a frozen final holdout.

    No fitting on holdout rows, including earlier holdout labels. Training data is
    purged if its target is not fully observed strictly before the prediction date.
    """
    holdout_start = pd.Timestamp(holdout_start)
    panel = panel.sort_values(["signal_date", "asset"]).copy()
    months = sorted(panel["signal_date"].unique())
    if not any(pd.Timestamp(x) >= holdout_start for x in months):
        raise ValueError("no final holdout period")
    predictions, audit = [], []
    folds = [("walk_forward", pd.Timestamp(x), panel[panel["signal_date"].eq(x)])
             for x in months if pd.Timestamp(x) < holdout_start]
    folds += [("frozen_holdout", holdout_start, panel[panel["signal_date"] >= holdout_start])]
    for phase, cutoff, test in folds:
        train = panel[(panel["signal_date"] < cutoff) & (panel["target_end"] < cutoff)]
        if train["month"].nunique() < min_train_months:
            if phase == "frozen_holdout":
                raise ValueError("insufficient pre-holdout training months")
            continue
        assert train["target_end"].max() < test["signal_date"].min()
        out = test[["asset", "sector", "signal_date", "target_end", "target_vol"]].copy()
        out["phase"], out["train_cutoff"] = phase, cutoff
        out["baseline_vol63"] = test["vol63"].to_numpy()
        for name, (features, model) in _models().items():
            model.fit(train[features], train["target_vol"])
            out[name] = np.maximum(0, model.predict(test[features]))
        predictions.append(out)
        audit.append({"phase": phase, "cutoff": cutoff, "train_rows": len(train),
                      "test_rows": len(test), "latest_train_target_end": train["target_end"].max(),
                      "earliest_test_signal": test["signal_date"].min()})
    pred = pd.concat(predictions, ignore_index=True)
    if pred.duplicated(["asset", "signal_date"]).any():
        raise AssertionError("duplicate out-of-sample prediction")
    return pred, pd.DataFrame(audit)


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    cols = ["baseline_vol63", *list(_models())]
    rows = []
    for phase, group in predictions.groupby("phase"):
        for sector, subset in [("ALL", group), *list(group.groupby("sector"))]:
            for model in cols:
                err = subset[model] - subset["target_vol"]
                rows.append({"phase": phase, "sector": sector, "model": model,
                             "n": len(subset), "mae": float(err.abs().mean()),
                             "rmse": float(np.sqrt(np.mean(err ** 2)))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_synthetic"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    daily, releases = synthetic_inputs(args.seed)
    panel = build_panel(daily, releases)
    pred, audit = evaluate(panel)
    summary = metrics(pred)
    args.output.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output / "predictions.csv", index=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    summary.to_csv(args.output / "metrics.csv", index=False)
    (args.output / "run_metadata.json").write_text(json.dumps({
        "data_origin": "SYNTHETIC; NOT INVESTMENT EVIDENCE",
        "seed": args.seed, "target": "next-month annualized realized volatility",
        "panel_rows": len(panel), "prediction_rows": len(pred),
        "holdout_start": "2023-01-01", "train_gap": "label end strictly before cutoff",
        "feature_availability": "disclosure published_at strictly before signal_date"
    }, indent=2))
    print("SYNTHETIC DEMONSTRATION — not historical market performance")
    print(summary[(summary.phase == "frozen_holdout") & (summary.sector == "ALL")].to_string(index=False))


if __name__ == "__main__":
    main()

