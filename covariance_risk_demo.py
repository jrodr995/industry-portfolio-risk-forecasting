"""Exploratory ten-industry covariance and fixed-exposure portfolio risk forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from public_factor_demo import (
    INDUSTRIES, SOURCES, HOLDOUT, build_aggregate_panel, evaluate_aggregate,
    parse_daily, validate_sample, verified_archive,
)
from har_garch_demo import qlike, FLOOR

PROTOCOL_HASH = "7c761fa9431ba8944545b64b0afc0d594907d56b4ffd2d5d921db804b036ae05"
MODELS = ["trailing63", "ewma", "ledoit_wolf", "ridge_scaled_corr"]
ASSETS = INDUSTRIES
TOL = 1e-10
WEIGHTS = {
    "equal_weight": np.full(10, .1),
    "energy_concentrated": np.array([.5 if a=="Enrgy" else .5/9 for a in ASSETS]),
    "long_short": np.array([.5 if a in ("HiTec","Hlth") else -.5 if a in ("Enrgy","Utils") else 0 for a in ASSETS]),
}
PAIRS = np.triu_indices(10,1)


def validate_covariance(matrix):
    m=np.asarray(matrix,dtype=float)
    if m.shape!=(10,10) or not np.isfinite(m).all() or not np.allclose(m,m.T,atol=TOL,rtol=0):
        raise ValueError("invalid or asymmetric covariance")
    eig=np.linalg.eigvalsh(m)
    if eig[0]<-TOL:
        raise ValueError("non-PSD covariance")
    return float(eig[0]), bool(eig[0]<=TOL)


def centered_covariance(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]!=10 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("invalid daily return window")
    z=x-x.mean(axis=0)
    m=(z.T@z)*252/len(x)
    validate_covariance(m)
    return m


def covariance_to_corr(m):
    validate_covariance(m)
    sd=np.sqrt(np.maximum(np.diag(m),0))
    if (sd<=0).any():
        raise ValueError("undefined correlation for zero marginal variance")
    c=m/np.outer(sd,sd)
    if not np.isfinite(c).all():
        raise ValueError("nonfinite correlation")
    return c


def ewma_history(returns):
    r=np.asarray(returns,dtype=float)
    if r.ndim!=2 or r.shape[1]!=10 or not len(r) or not np.isfinite(r).all():
        raise ValueError("invalid EWMA returns")
    result=np.empty((len(r),10,10))
    state=np.outer(r[0],r[0])
    for i, row in enumerate(r):
        state=.94*state+.06*np.outer(row,row)
        result[i]=252*state
    return result


def forecast_matrices(history, ridge_vol, ewma_matrix):
    r=np.asarray(history,dtype=float)
    if r.shape!=(63,10):
        raise ValueError("trailing window must contain 63 daily rows")
    sample=centered_covariance(r)
    corr=covariance_to_corr(sample)
    lw=LedoitWolf(assume_centered=False).fit(r)
    shrink=lw.covariance_*252
    v=np.asarray(ridge_vol,dtype=float)
    if v.shape!=(10,) or (v<0).any() or not np.isfinite(v).all():
        raise ValueError("invalid frozen marginal forecasts")
    scaled=corr*np.outer(v,v)
    matrices={"trailing63":sample,"ewma":ewma_matrix,"ledoit_wolf":shrink,"ridge_scaled_corr":scaled}
    for m in matrices.values():
        validate_covariance(m)
    return matrices,float(lw.shrinkage_)


def portfolio_variance(matrix,weights):
    validate_covariance(matrix)
    w=np.asarray(weights,dtype=float)
    if w.shape!=(10,) or not np.isfinite(w).all():
        raise ValueError("invalid exposure vector")
    v=float(w@matrix@w)
    if v < -TOL:
        raise ValueError("negative portfolio variance")
    return max(0,v),v<0


def risk_decomposition(matrix,weights):
    variance,_=portfolio_variance(matrix,weights)
    sigma=np.sqrt(variance)
    if sigma<=0:
        raise ValueError("undefined Euler decomposition at zero volatility")
    marginal=matrix@weights/sigma
    component=weights*marginal
    if not np.isclose(component.sum(),sigma,atol=TOL,rtol=0):
        raise ValueError("Euler sum mismatch")
    return {"volatility":float(sigma),"net":float(weights.sum()),"gross":float(np.abs(weights).sum()),
            "negative_components":int((component<0).sum()),"sum_component":float(component.sum()),
            "contributions":{a:{"weight":float(weights[i]),"marginal_volatility":float(marginal[i]),
                                "component_volatility":float(component[i]),
                                "fraction_of_portfolio_vol":float(component[i]/sigma)}
                             for i,a in enumerate(ASSETS)}}


def build_covariance_audit(industry,predictions):
    if list(industry.columns)!=list(ASSETS) or not industry.index.is_monotonic_increasing or industry.index.has_duplicates:
        raise ValueError("unexpected daily calendar or industry order")
    if predictions.duplicated(["asset","signal_date"]).any():
        raise ValueError("duplicate origin/asset")
    ew=ewma_history(industry.to_numpy())
    records=[];portfolios=[];psd=[];decomposition=None
    for origin,g in predictions.groupby("signal_date",sort=True):
        if len(g)!=10 or set(g.asset)!=set(ASSETS):
            raise ValueError("incomplete sector group")
        g=g.set_index("asset").loc[ASSETS]
        for col in ("feature_end","target_start","target_end","signal_month"):
            if g[col].nunique()!=1:
                raise ValueError("inconsistent origin metadata")
        feature_end=g.feature_end.iloc[0]; target_start=g.target_start.iloc[0]; target_end=g.target_end.iloc[0]
        if not (feature_end<origin<target_start<=target_end and str(origin.to_period("M"))==g.signal_month.iloc[0] and feature_end.to_period("M")==origin.to_period("M")-1 and target_start.to_period("M")==origin.to_period("M")+1 and target_end.to_period("M")==origin.to_period("M")+1):
            raise ValueError("invalid covariance chronology")
        periods=industry.index.to_period("M")
        origin_dates=industry.index[periods==origin.to_period("M")]
        feature_dates=industry.index[periods==feature_end.to_period("M")]
        target_dates=industry.index[periods==target_start.to_period("M")]
        if origin!=origin_dates[-1] or feature_end!=feature_dates[-1] or target_start!=target_dates[0] or target_end!=target_dates[-1]:
            raise ValueError("incomplete actual trading month boundaries")
        i=industry.index.get_loc(feature_end)
        if i<62:
            raise ValueError("insufficient past daily returns")
        target_window=industry.loc[target_start:target_end].to_numpy()
        target=centered_covariance(target_window)
        if len(target_window)<15 or not np.allclose(np.diag(target),g.target_vol.to_numpy()**2,atol=TOL,rtol=0):
            raise ValueError("covariance target differs from original diagonal")
        target_corr=covariance_to_corr(target)
        matrices,shrinkage=forecast_matrices(industry.iloc[i-62:i+1].to_numpy(),g.ridge_factors.to_numpy(),ew[i])
        if not np.allclose(np.diag(matrices["ridge_scaled_corr"]),g.ridge_factors.to_numpy()**2,atol=TOL,rtol=0):
            raise ValueError("Ridge marginal diagonal mismatch")
        actual_eq=np.sqrt(portfolio_variance(target,WEIGHTS["equal_weight"])[0])
        month=g.signal_month.iloc[0]
        ev,singular=validate_covariance(target)
        psd.append({"signal_month":month,"model":"realized","min_eigen":ev,"singular":singular})
        for name,matrix in matrices.items():
            ev,singular=validate_covariance(matrix)
            psd.append({"signal_month":month,"model":name,"min_eigen":ev,"singular":singular})
            corr=covariance_to_corr(matrix)
            records.append({"signal_date":origin,"signal_month":month,"feature_end":feature_end,
                            "target_start":target_start,"target_end":target_end,"model":name,
                            "frobenius":float(np.linalg.norm(matrix-target,ord="fro")),
                            "correlation_mae":float(np.abs(corr[PAIRS]-target_corr[PAIRS]).mean()),
                            "forecast_mean_correlation":float(corr[PAIRS].mean()),
                            "realized_mean_correlation":float(target_corr[PAIRS].mean()),
                            "shrinkage":shrinkage if name=="ledoit_wolf" else None,
                            "stress":actual_eq>=.30})
            for label,w in WEIGHTS.items():
                actual,actual_roundoff=portfolio_variance(target,w)
                forecast,forecast_roundoff=portfolio_variance(matrix,w)
                portfolios.append({"signal_date":origin,"signal_month":month,"model":name,
                                   "portfolio":label,"realized_variance":actual,"predicted_variance":forecast,
                                   "actual_roundoff":actual_roundoff,"prediction_roundoff":forecast_roundoff,
                                   "stress":actual_eq>=.30})
        if month=="2024-11":
            decomposition={k:risk_decomposition(matrices["ridge_scaled_corr"],w) for k,w in WEIGHTS.items()}
    return pd.DataFrame(records),pd.DataFrame(portfolios),pd.DataFrame(psd),decomposition


def matrix_scores(frame):
    return {name:{"months":len(g),"frobenius":float(g.frobenius.mean()),
                  "correlation_mae":float(g.correlation_mae.mean()),
                  "forecast_mean_correlation":float(g.forecast_mean_correlation.mean()),
                  "realized_mean_correlation":float(g.realized_mean_correlation.mean())}
            for name,g in frame.groupby("model")}


def portfolio_scores(frame):
    result={}
    for (label,name),g in frame.groupby(["portfolio","model"]):
        a=g.realized_variance.to_numpy();p=g.predicted_variance.to_numpy();e=np.sqrt(p)-np.sqrt(a)
        if not np.isfinite(a).all() or not np.isfinite(p).all() or (a<0).any() or (p<0).any() or a.mean()<=0:
            raise ValueError("invalid portfolio score inputs")
        result.setdefault(label,{})[name]={"months":len(g),"vol_mae":float(np.abs(e).mean()),
            "vol_rmse":float(np.sqrt(np.mean(e**2))),"variance_mse":float(np.mean((p-a)**2)),
            "qlike":float(np.mean(qlike(a,p))),"calibration_ratio":float(p.mean()/a.mean()),
            "actual_floor_count":int((a<FLOOR).sum()),"forecast_floor_count":int((p<FLOOR).sum()),
            "actual_negative_roundoff_count":int(g.actual_roundoff.sum()),
            "forecast_negative_roundoff_count":int(g.prediction_roundoff.sum())}
    return result


def paired_bootstrap(matrix_frame,portfolio_frame,reps=5000,block=6,seed=20261209):
    matrix=matrix_frame.pivot(index="signal_month",columns="model",values="frobenius")
    eq=portfolio_frame.loc[portfolio_frame.portfolio.eq("equal_weight")].copy()
    eq["qlike"]=qlike(eq.realized_variance,eq.predicted_variance)
    portfolios=eq.pivot(index="signal_month",columns="model",values="qlike")
    if not matrix.index.equals(portfolios.index) or set(matrix)!=set(MODELS) or set(portfolios)!=set(MODELS):
        raise ValueError("missing common metric coverage")
    periods=pd.PeriodIndex(matrix.index,freq="M")
    n=len(periods)
    if n<block or not periods.equals(pd.period_range(periods[0],periods[-1],freq="M")) or not np.isfinite(matrix).all().all() or not np.isfinite(portfolios).all().all():
        raise ValueError("invalid block calendar")
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,n-block+1,size=(reps,(n+block-1)//block))
    idx=(starts[:,:,None]+np.arange(block)[None,None,:]).reshape(reps,-1)[:,:n]
    result={}
    for label,frame in (("frobenius",matrix),("equal_weight_qlike",portfolios)):
        paired=frame.subtract(frame.trailing63,axis=0)
        draws=paired.to_numpy()[idx].mean(axis=1)
        result[label]={name:{"mean_difference":float(paired[name].mean()),
                             "interval":[float(x) for x in np.quantile(draws[:,j],[.025,.975])]}
                       for j,name in enumerate(paired.columns)}
    return result


def run(data,output,download=False):
    protocol=Path(__file__).with_name("COVARIANCE_PROTOCOL.md")
    if hashlib.sha256(protocol.read_bytes()).hexdigest()!=PROTOCOL_HASH:
        raise ValueError("protocol changed")
    raw={k:parse_daily(verified_archive(k,data,download),k) for k in SOURCES}
    industry,factors=validate_sample(raw["industry"],raw["factors"])
    panel=build_aggregate_panel(industry,factors)
    pred,audit=evaluate_aggregate(panel)
    pred=pred.loc[pred.phase.eq("frozen_holdout")].copy()
    fit=audit.loc[audit.phase.eq("frozen_holdout")].iloc[0]
    if fit.train_rows!=3320 or fit.latest_training_target_end>=pd.Timestamp(HOLDOUT) or len(pred)!=830 or pred.signal_month.nunique()!=83:
        raise ValueError("original frozen split shifted")
    matrices,portfolios,psd,decomposition=build_covariance_audit(industry,pred)
    if len(matrices)!=83*4 or len(portfolios)!=83*4*3 or len(psd)!=83*5 or decomposition is None:
        raise ValueError("common evaluation sample changed")
    results={"protocol_hash":PROTOCOL_HASH,"train_rows":int(fit.train_rows),"months":83,
             "origin_start":str(pred.signal_date.min().date()),"origin_end":str(pred.signal_date.max().date()),
             "target_end":str(pred.target_end.max().date()),"train_target_end":str(fit.latest_training_target_end.date()),
             "matrix_scores":matrix_scores(matrices),"portfolio_scores":portfolio_scores(portfolios),
             "psd":{name:{"min_eigen":float(g.min_eigen.min()),"singular_count":int(g.singular.sum()),"matrices":len(g)}
                    for name,g in psd.groupby("model")},
             "shrinkage":{label:float(getattr(matrices.shrinkage.dropna(),label)()) for label in ["min","median","max"]},
             "stress":{"stress_months":int(matrices.loc[matrices.stress,"signal_month"].nunique()),
                       "nonstress_months":int(matrices.loc[~matrices.stress,"signal_month"].nunique()),
                       "matrix_scores_stress":matrix_scores(matrices.loc[matrices.stress]),
                       "matrix_scores_nonstress":matrix_scores(matrices.loc[~matrices.stress]),
                       "portfolio_scores_stress":portfolio_scores(portfolios.loc[portfolios.stress]),
                       "portfolio_scores_nonstress":portfolio_scores(portfolios.loc[~portfolios.stress])},
             "paired_vs_trailing63":paired_bootstrap(matrices,portfolios),
             "fixed_example_2024_11":decomposition}
    output.mkdir(parents=True,exist_ok=True)
    matrices.to_csv(output/"matrix_loss_rows.csv",index=False)
    portfolios.to_csv(output/"portfolio_loss_rows.csv",index=False)
    psd.to_csv(output/"matrix_psd_audit.csv",index=False)
    (output/"covariance_results.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("public_demo_data"))
    p.add_argument("--output",type=Path,default=Path("results_covariance"))
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    print(json.dumps(run(a.data_dir,a.output,a.download),indent=2))


if __name__=="__main__":
    main()

