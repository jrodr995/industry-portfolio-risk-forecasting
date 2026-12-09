"""Retrospective stock-month risk benchmark on Chen & Zimmermann's CC BY 4.0 release."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REVISION = "dd1054254c4501776432caa6d7ce5ecd9586f6a9"
SOURCE = f"hf://datasets/OpenSourceAP/CrossSection@{REVISION}/Firm Level Characteristics/Predictors.parquet"
COLS = ["permno", "yyyymm", "RealizedVol", "IdioVol3F", "BM"]

def panel(raw):
    x = raw[COLS].copy()
    if x[["permno", "yyyymm"]].isna().any().any() or x.duplicated(["permno", "yyyymm"]).any():
        raise ValueError("missing or duplicate security-month key")
    x["month"] = pd.to_datetime(x.yyyymm.astype(str), format="%Y%m").dt.to_period("M")
    x = x.loc[x.month <= pd.Period("2025-12")].copy()
    for c in COLS[2:]:
        x[c] = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    x.loc[x.RealizedVol < 0, "RealizedVol"] = np.nan
    x.loc[x.IdioVol3F < 0, "IdioVol3F"] = np.nan
    y = x[["permno", "month", "RealizedVol"]].rename(columns={"month":"target_month", "RealizedVol":"target"})
    x["target_month"] = x.month + 1
    x = x.merge(y, on=["permno","target_month"], how="left", validate="one_to_one")
    x = x.loc[x.month >= pd.Period("2000-01")].copy()
    return x

def evaluate(raw):
    p = panel(raw)
    observed = p.RealizedVol.notna()
    usable = p.loc[observed & p.target.notna()].copy()
    train = usable.loc[usable.target_month < pd.Period("2018-01")]
    test = usable.loc[usable.month >= pd.Period("2018-01")].copy()
    if train.empty or test.empty:
        raise ValueError("empty train or holdout")
    test["persistence"] = test.RealizedVol
    for name, cols in (("ridge_vol", ["RealizedVol"]), ("ridge_characteristics", ["RealizedVol","IdioVol3F","BM"])):
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))
        model.fit(train[cols], train.target)
        test[name] = np.maximum(model.predict(test[cols]),0)
    def metrics(df, col):
        error = df[col] - df.target
        return {"mae": float(error.abs().mean()), "rmse": float(np.sqrt((error**2).mean()))}
    names = ["persistence","ridge_vol","ridge_characteristics"]
    by_year = {str(year): {n:metrics(g,n) for n in names} for year,g in test.groupby(test.target_month.dt.year)}
    eligible = p.loc[observed & (p.month >= pd.Period("2018-01")) & (p.target_month <= p.month.max())]
    return {"source_revision":REVISION, "raw_rows":len(raw), "train_rows":len(train), "test_rows":len(test),
        "test_securities":int(test.permno.nunique()), "first_test_target":str(test.target_month.min()),"last_test_target":str(test.target_month.max()),
        "holdout_eligible_origins":len(eligible),"holdout_missing_next_month":int(eligible.target.isna().sum()),
        "metrics":{n:metrics(test,n) for n in names},"by_target_year":by_year}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--output",type=Path,default=Path("stock_risk_results.json"))
    args=parser.parse_args()
    if args.cache and args.cache.exists():
        raw=pd.read_parquet(args.cache, columns=COLS)
    else:
        raw=pd.read_parquet(SOURCE, columns=COLS)
        if args.cache:
            args.cache.parent.mkdir(parents=True,exist_ok=True)
            raw.to_parquet(args.cache,index=False)
    result=evaluate(raw)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=="__main__":
    main()
