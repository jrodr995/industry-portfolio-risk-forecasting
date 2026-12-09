"""Fixed HAR-inspired and GARCH volatility benchmarks on the original exploratory holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import LinearRegression

from public_factor_demo import (
    BASE, EXTRA, SOURCES, INDUSTRIES, HOLDOUT, build_aggregate_panel,
    evaluate_aggregate, parse_daily, validate_sample, verified_archive,
)

FLOOR = 1e-8
HORIZONS = (5,21,63)
HAR = [f"log_rv{n}" for n in HORIZONS]
REFS = ["trailing63","ewma","ridge_base","ridge_factors"]
MODELS = REFS + ["har_inspired","garch11"]
PROTOCOL_HASH = "152f9b2b3e1701f4385b42581c55f86c06f472ebe73df62f75028cb127218de9"
KEY = ["asset","signal_date"]
CUTOFF = pd.Timestamp(HOLDOUT)


def attach_har(panel, industry):
    parts=[]
    for asset in industry:
        f=pd.DataFrame(index=industry.index)
        for n,col in zip(HORIZONS,HAR):
            f[col]=np.log((industry[asset].pow(2).rolling(n,min_periods=n).mean()*252).clip(lower=FLOOR))
        f["asset"]=asset
        f["feature_end"]=f.index
        parts.append(f.reset_index(drop=True))
    ff=pd.concat(parts,ignore_index=True)
    joined=panel.merge(ff,on=["asset","feature_end"],how="left",validate="many_to_one",sort=False)
    if not joined[KEY].equals(panel[KEY].reset_index(drop=True)) or not np.isfinite(joined[HAR]).all().all():
        raise ValueError("HAR common keys or feature coverage changed")
    return joined


def fit_har(train):
    if not ((train.signal_date<CUTOFF)&(train.target_end<CUTOFF)).all():
        raise ValueError("HAR train boundary")
    y=np.log(np.maximum(train.target_vol.to_numpy()**2,FLOOR))
    model=LinearRegression().fit(train[HAR],y)
    smear=float(np.exp(y-model.predict(train[HAR])).mean())
    if not np.isfinite(smear) or smear<=0:
        raise ValueError("invalid training smearing")
    return model,smear


def predict_har(model,smear,rows):
    raw=np.exp(model.predict(rows[HAR]))*smear
    if not np.isfinite(raw).all() or (raw<=0).any():
        raise ValueError("invalid HAR variance prediction")
    return np.sqrt(np.maximum(raw,FLOOR)),int((raw<FLOOR).sum())


def validate_garch(params):
    omega,alpha,beta=np.asarray(params,dtype=float)
    if not np.isfinite([omega,alpha,beta]).all() or omega<=0 or alpha<0 or beta<0 or alpha+beta>0.999+1e-10:
        raise ValueError("nonstationary or invalid GARCH parameters")
    return omega,alpha,beta


def filter_variance(r,params,initial):
    omega,alpha,beta=validate_garch(params)
    r=np.asarray(r,dtype=float)
    if not len(r) or not np.isfinite(r).all() or not np.isfinite(initial) or initial<=0:
        raise ValueError("invalid GARCH return sequence or initial variance")
    if len(r)==1:
        return np.array([initial])
    h=np.r_[initial,lfilter([1.0],[1.0,-beta],omega+alpha*r[:-1]**2,zi=[beta*initial])[0]]
    if not np.isfinite(h).all() or (h<=0).any():
        raise ValueError("invalid conditional variance")
    return h


def fit_garch(series):
    # Input is daily decimal returns, but numerical fit uses daily percent units.
    train=series.loc[series.index<CUTOFF].to_numpy()*100
    if len(train)<63 or not np.isfinite(train).all():
        raise ValueError("insufficient GARCH training data")
    initial=float(np.mean(train[:63]**2))
    var=float(np.mean(train**2))
    if initial<=0 or var<=0:
        raise ValueError("degenerate training variance")
    def objective(params):
        # SLSQP can probe infeasible values; fail those objective evaluations.
        try:
            h=filter_variance(train,params,initial)
            return float(.5*np.mean(np.log(h)+train**2/h))
        except ValueError:
            return 1e12
    result=minimize(objective,[.05*var,.05,.90],method="SLSQP",
                    bounds=[(1e-9,100*var),(0,.999),(0,.999)],
                    constraints=[{"type":"ineq","fun":lambda p:.999-p[1]-p[2]}],
                    options={"maxiter":1000,"ftol":1e-12})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError("GARCH fit failed; no alternative start or model tuning")
    params=validate_garch(result.x)
    return params,initial,{"omega_percent_squared":params[0],"alpha":params[1],"beta":params[2],
                           "initial_variance_percent_squared":initial,"mean_gaussian_quasi_loss":float(result.fun),
                           "iterations":int(result.nit),"training_daily_rows":len(train)}


def garch_target_variance(current_return,current_h,params):
    omega,alpha,beta=validate_garch(params)
    next_h=omega+alpha*current_return**2+beta*current_h
    projected=[]
    for step in range(1,43):
        if step>=22:
            projected.append(next_h)
        next_h=omega+(alpha+beta)*next_h
    result=float(np.mean(projected)*252/10000)
    if not np.isfinite(result) or result<=0:
        raise ValueError("invalid forecast variance")
    return result


def predict_garch(series,rows,params,initial):
    # Causal filtering over actual returns; indexing by feature_end never reads future returns.
    raw=series.to_numpy()*100
    h=filter_variance(raw,params,initial)
    loc=series.index.get_indexer(rows.feature_end)
    if (loc<0).any():
        raise ValueError("missing GARCH feature end")
    v=np.array([garch_target_variance(raw[i],h[i],params) for i in loc])
    return np.sqrt(v)


def qlike(actual,pred):
    a=np.maximum(np.asarray(actual,dtype=float),FLOOR)
    p=np.maximum(np.asarray(pred,dtype=float),FLOOR)
    if not np.isfinite(a).all() or not np.isfinite(p).all() or (np.asarray(actual)<0).any() or (np.asarray(pred)<0).any():
        raise ValueError("invalid variance score")
    ratio=a/p
    return ratio-np.log(ratio)-1


def score_rows(rows):
    if rows.empty:
        raise ValueError("empty scoring rows")
    actual=rows.target_vol.to_numpy()
    av=actual**2
    metrics={}
    for name in MODELS:
        pred=rows[name].to_numpy()
        if (actual<0).any() or (pred<0).any():
            raise ValueError("negative volatility")
        pv=pred**2
        metrics[name]={"vol_mae":float(np.mean(np.abs(pred-actual))),
                       "vol_rmse":float(np.sqrt(np.mean((pred-actual)**2))),
                       "variance_mse":float(np.mean((pv-av)**2)),
                       "qlike":float(qlike(av,pv).mean()),
                       "variance_calibration_ratio":float(pv.mean()/av.mean()),
                       "prediction_qlike_floor_count":int((pv<FLOOR).sum())}
    return {"rows":len(rows),"target_qlike_floor_count":int((av<FLOOR).sum()),"models":metrics}


def qlike_bootstrap(rows,reps=5000,block=6,seed=20261209):
    if rows.duplicated(KEY).any():
        raise ValueError("duplicate forecast")
    base=qlike(rows.target_vol**2,rows.ridge_factors**2)
    f=rows[["signal_month","asset"]].copy()
    for m in MODELS:
        f[m]=qlike(rows.target_vol**2,rows[m]**2)-base
    grouped=f.groupby("signal_month",sort=True)
    if any(len(g)!=10 or set(g.asset)!=set(INDUSTRIES) for _,g in grouped):
        raise ValueError("incomplete industry group")
    by=grouped[MODELS].mean()
    p=pd.PeriodIndex(by.index,freq="M")
    if len(p)<block or not p.equals(pd.period_range(p[0],p[-1],freq="M")):
        raise ValueError("invalid bootstrap calendar")
    n=len(p);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(reps,(n+block-1)//block))
    idx=(starts[:,:,None]+np.arange(block)[None,None,:]).reshape(reps,-1)[:,:n]
    draws=by.to_numpy()[idx].mean(axis=1)
    return {m:{"mean_difference":float(by[m].mean()),
               "interval":[float(x) for x in np.quantile(draws[:,i],[.025,.975])]} for i,m in enumerate(MODELS)}


def run(data,output,download=False):
    protocol=Path(__file__).with_name("HAR_GARCH_PROTOCOL.md")
    if hashlib.sha256(protocol.read_bytes()).hexdigest()!=PROTOCOL_HASH:
        raise ValueError("protocol changed")
    raw={k:parse_daily(verified_archive(k,data,download),k) for k in SOURCES}
    industry,factors=validate_sample(raw["industry"],raw["factors"])
    panel=build_aggregate_panel(industry,factors)
    joined=attach_har(panel,industry)
    train=joined.loc[joined.signal_date.lt(CUTOFF)&joined.target_end.lt(CUTOFF)]
    test=joined.loc[joined.signal_date.ge(CUTOFF)].copy()
    if len(train)!=3320 or len(test)!=830:
        raise ValueError("common sample changed")
    model,smear=fit_har(train)
    har,floor_count=predict_har(model,smear,test)
    pred,audit=evaluate_aggregate(panel)
    pred=pred.loc[pred.phase.eq("frozen_holdout")].reset_index(drop=True)
    if not pred[KEY].equals(test[KEY].reset_index(drop=True)):
        raise ValueError("baseline keys changed")
    pred["har_inspired"]=har
    pred["garch11"]=np.nan
    fit_meta={}
    for asset in INDUSTRIES:
        params,initial,info=fit_garch(industry[asset])
        mask=pred.asset.eq(asset)
        corresponding=test.loc[test.asset.eq(asset)]
        pred.loc[mask,"garch11"]=predict_garch(industry[asset],corresponding,params,initial)
        fit_meta[asset]=info
    if not np.isfinite(pred[MODELS]).all().all():
        raise ValueError("invalid forecast")
    results={"protocol_hash":PROTOCOL_HASH,"train_rows":len(train),"holdout_rows":len(pred),
             "train_last_target":str(train.target_end.max().date()),"first_origin":str(pred.signal_date.min().date()),
             "last_origin":str(pred.signal_date.max().date()),"last_target":str(pred.target_end.max().date()),
             "har":{"features":HAR,"coef":model.coef_.tolist(),"intercept":float(model.intercept_),
                    "smearing_factor":smear,"forecast_variance_floor_count":floor_count,
                    "training_target_floor_count":int((train.target_vol**2<FLOOR).sum())},
             "garch_parameters":fit_meta,"overall":score_rows(pred),
             "stress_by_realized_target":{"ge_0_30":score_rows(pred.loc[pred.target_vol.ge(.30)]),
                                          "lt_0_30":score_rows(pred.loc[pred.target_vol.lt(.30)])},
             "paired_qlike_vs_ridge_factors":qlike_bootstrap(pred),"variance_floor":FLOOR}
    output.mkdir(parents=True,exist_ok=True)
    pred.to_csv(output/"har_garch_predictions.csv",index=False)
    (output/"har_garch_results.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("public_demo_data"))
    p.add_argument("--output",type=Path,default=Path("results_har_garch"))
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    print(json.dumps(run(a.data_dir,a.output,a.download),indent=2))


if __name__=="__main__":
    main()

