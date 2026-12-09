"""Frozen FIZ-trained models evaluated on a later, separately pinned CIZ archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from macro_augmentation_demo import CONTROL, MACRO, KEY, attach_macro, loss_effect, monthly_bootstrap, predict_frozen
from macro_vintage_audit import FEATURES as MACRO_SPECS, SPECS, obtain_workbook, read_workbook, select_asof
from public_factor_demo import (
    BASE, FACTORS, INDUSTRIES, SOURCES, build_aggregate_panel, evaluate_aggregate,
    parse_daily, validate_sample, verified_archive,
)

PROTOCOL_SHA256 = "f8791be9c35fbd184890df032e1044c12fbd4eb1ca4f374fb20d93a95c5811a3"
AMENDMENT_SHA256 = "ee4ca61c86ec55cc5536c0b121f85954612c2772459480425d76aa99f9489e61"
CIZ_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
CIZ_HASH = {"industry": "2726b844b8097e5622b53c6701987509f729e4ce6d74230bb0c4f62e74c00231",
            "factors": "22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa"}
CIZ_RETRIEVED = "2026-12-09T20:32:38Z"
CIZ_VINTAGE = "202610"
END = "2026-09-30"
CUTOFF = pd.Timestamp("2018-01-01")
EXT_START = pd.Timestamp("2025-01-01")
EXT_LAST = pd.Timestamp("2026-08-31")
FEATURES = {"ridge_base": BASE, "baseline": CONTROL, "augmented": CONTROL + MACRO}
MODELS = ["trailing63", "ewma", *FEATURES]


def read_ciz(key, directory, download=False):
    name = SOURCES[key][0]
    path = directory/name
    if path.exists():
        raw = path.read_bytes()
    elif download:
        request = urllib.request.Request(CIZ_URL+name, headers={"User-Agent": "Public-Research-Demo/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.geturl() != CIZ_URL+name:
                raise ValueError("unexpected CIZ URL")
            raw = response.read(20_000_001)
    else:
        raise FileNotFoundError(name)
    if len(raw)>20_000_000 or hashlib.sha256(raw).hexdigest()!=CIZ_HASH[key]:
        raise ValueError("CIZ source hash changed; no silent update")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if len(members)!=1 or not members[0].filename.lower().endswith(".csv") or members[0].file_size>20_000_000:
            raise ValueError("unexpected CIZ archive member")
        table = parse_ciz(archive.read(members[0]), key)
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return table


def parse_ciz(raw, key):
    lines=raw.decode("utf-8-sig").splitlines()
    if not any(f"{CIZ_VINTAGE} CRSP database" in line for line in lines[:10]):
        raise ValueError("unexpected CIZ vintage header")
    expected=INDUSTRIES if key=="industry" else FACTORS
    if key=="industry":
        start=[i for i,x in enumerate(lines) if x.strip()=="Average Value Weighted Returns -- Daily"]
        if len(start)!=1:
            raise ValueError("missing or duplicate value-weighted section")
        lines=lines[start[0]+1:]
    rows=[]; started=False
    for line in lines:
        fields=[x.strip() for x in next(csv.reader([line]))]
        if not started:
            started=fields==["",*expected]
        elif not fields or not re.fullmatch(r"\d{8}",fields[0]):
            break
        elif len(fields)!=len(expected)+1:
            raise ValueError("malformed daily CIZ row")
        else:
            rows.append(fields)
    if not rows:
        raise ValueError("empty CIZ daily table")
    frame=pd.DataFrame(rows,columns=["date",*expected]).set_index("date")
    frame.index=pd.to_datetime(frame.index,format="%Y%m%d",errors="raise")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("invalid CIZ daily calendar")
    return frame.apply(pd.to_numeric,errors="raise").replace([-99.99,-999],np.nan)/100


def fit_fiz(old):
    train=old.loc[old.signal_date.lt(CUTOFF)&old.target_end.lt(CUTOFF)]
    if len(train)!=3320 or train.signal_month.nunique()!=332 or train.target_end.max()!=pd.Timestamp("2017-12-29"):
        raise ValueError("old frozen training keys shifted")
    models={}
    for key,cols in FEATURES.items():
        model=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        models[key]=model.fit(train[cols],train.target_vol)
    return models, train


def predict(panel,models):
    if panel.duplicated(KEY).any() or any(c.startswith("retrospective") for c in panel):
        raise ValueError("duplicate key or retrospective data")
    if not ((panel.feature_end<panel.signal_date)&(panel.signal_date<panel.target_start)&(panel.target_start<=panel.target_end)).all():
        raise ValueError("forecast chronology")
    columns=list(dict.fromkeys(c for name in models for c in FEATURES[name]))
    if not np.isfinite(panel[columns]).all().all():
        raise ValueError("nonfinite predictor")
    out=panel[["asset","signal_month","feature_end","signal_date","target_start","target_end","target_vol"]].copy()
    out["trailing63"]=panel.vol63.to_numpy()
    out["ewma"]=panel.ewma.to_numpy()
    for name in models:
        cols=FEATURES[name]
        out[name]=np.maximum(0,models[name].predict(panel[cols]))
    return out


def select_extension(panel):
    selected=panel.loc[panel.signal_date.between(EXT_START,EXT_LAST)].copy()
    periods=pd.period_range("2025-01","2026-08",freq="M").astype(str).tolist()
    if sorted(selected.signal_month.unique())!=periods or len(selected)!=200:
        raise ValueError("extension window incomplete")
    if any(set(g.asset)!=set(INDUSTRIES) or len(g)!=len(INDUSTRIES) for _,g in selected.groupby("signal_month")):
        raise ValueError("extension industry coverage invalid")
    if selected.target_end.max()!=pd.Timestamp(END) or (selected.target_end>pd.Timestamp(END)).any():
        raise ValueError("extension outcome end changed")
    return selected


def drift(left,right):
    if not left.columns.equals(right.columns):
        raise ValueError("drift fields mismatch")
    common=left.index.intersection(right.index)
    delta=(right.loc[common]-left.loc[common]).abs()
    return {"common_rows":len(common),"fiz_only_rows":len(left.index.difference(right.index)),
            "ciz_only_rows":len(right.index.difference(left.index)),
            "fields":{c:{"mean_abs_difference":float(delta[c].mean()),
                         "max_abs_difference":float(delta[c].max()),
                         "changed_rows_abs_gt_1e_12":int((delta[c]>1e-12).sum())} for c in delta}}


def scores(pred):
    return {m:{"mae":float((pred[m]-pred.target_vol).abs().mean()),
               "rmse":float(np.sqrt(np.mean((pred[m]-pred.target_vol)**2)))} for m in MODELS if m in pred}


def availability_preflight(panel,tables):
    rows=[]
    for origin in sorted(panel.signal_date.unique()):
        for feature in MACRO_SPECS:
            rows.append(select_asof(tables[feature.series],feature,pd.Timestamp(origin).date()))
    audit=pd.DataFrame(rows)
    missing=audit.loc[audit.feature_status.ne("available")]
    complete=panel.loc[~panel.signal_date.isin(pd.to_datetime(missing.signal_date))].copy()
    if len(audit)!=80 or len(complete)!=170:
        raise ValueError("unexpected extension availability; review before scoring")
    expected=["2026-02-27","2026-03-31","2026-04-30"]
    if missing.signal_date.tolist()!=expected or not missing.feature.eq("unemployment_change_3m_pp").all():
        raise ValueError("unexpected missing origin/feature")
    return complete,audit,missing


def gapped_bootstrap(full,matched,block=6,reps=5000,seed=20261209):
    grid=pd.PeriodIndex(sorted(full.signal_month.unique()),freq="M")
    if len(grid)!=20 or not grid.equals(pd.period_range("2025-01","2026-08",freq="M")):
        raise ValueError("unexpected full calendar")
    if len(matched)!=170 or matched.duplicated(KEY).any():
        raise ValueError("unexpected matched coverage")
    f=matched.copy()
    eb=f.baseline-f.target_vol
    ea=f.augmented-f.target_vol
    f=f.assign(ba=eb.abs(),aa=ea.abs(),bs=eb**2,ass=ea**2)
    g=f.groupby("signal_month")
    if any(len(rows)!=10 or set(rows.asset)!=set(INDUSTRIES) for _,rows in g):
        raise ValueError("incomplete industry group")
    stats=g[["ba","aa","bs","ass"]].mean()
    stats.index=pd.PeriodIndex(stats.index,freq="M")
    vals=stats.reindex(grid).to_numpy()
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,len(grid)-block+1,size=(reps,(len(grid)+block-1)//block))
    idx=(starts[:,:,None]+np.arange(block)[None,None,:]).reshape(reps,-1)[:,:len(grid)]
    sampled=vals[idx]
    counts=np.isfinite(sampled[:,:,0]).sum(axis=1)
    if (counts==0).any():
        raise ValueError("calendar bootstrap draw has no complete observations")
    means=np.nanmean(sampled,axis=1)
    diffs={"mae":means[:,1]-means[:,0],"rmse":np.sqrt(means[:,3])-np.sqrt(means[:,2])}
    return {"intervals":{k:[float(x) for x in np.quantile(v,[.025,.975])] for k,v in diffs.items()},
            "complete_months_per_draw_range":[int(counts.min()),int(counts.max())],
            "block":block,"reps":reps,"seed":seed}


def hoursafe_source_meta():
    return {k:{"url":CIZ_URL+SOURCES[k][0],"sha256":CIZ_HASH[k]} for k in CIZ_HASH}


def run(fiz_dir,ciz_dir,macro_dir,output,download=False):
    protocol=Path(__file__).with_name("TEMPORAL_EXTENSION_PROTOCOL.md")
    if hashlib.sha256(protocol.read_bytes()).hexdigest()!=PROTOCOL_SHA256:
        raise ValueError("protocol changed")
    amendment=Path(__file__).with_name("TEMPORAL_EXTENSION_AMENDMENT.md")
    if hashlib.sha256(amendment.read_bytes()).hexdigest()!=AMENDMENT_SHA256:
        raise ValueError("amendment changed")
    f={k:parse_daily(verified_archive(k,fiz_dir,download),k) for k in SOURCES}
    c={k:read_ciz(k,ciz_dir,download) for k in SOURCES}
    fi,ff=validate_sample(f["industry"],f["factors"])
    ci,cf=validate_sample(c["industry"],c["factors"],end=END)
    tables={s.code:read_workbook(s,obtain_workbook(s,macro_dir,download)) for s in SPECS}
    fp,fa=attach_macro(build_aggregate_panel(fi,ff),tables)
    cp=build_aggregate_panel(ci,cf)
    models,train=fit_fiz(fp)
    old=fp.loc[fp.signal_date.ge(CUTOFF)]
    old_pred=predict(old,models)
    reproduced,_=predict_frozen(fp)
    prior, _=evaluate_aggregate(fp)
    prior=prior.loc[prior.phase.eq("frozen_holdout")]
    if not prior[KEY].reset_index(drop=True).equals(old_pred[KEY].reset_index(drop=True)):
        raise AssertionError("prior FIZ keys shifted")
    maxdiff=max(float(np.max(np.abs(old_pred.baseline.to_numpy()-prior.ridge_factors.to_numpy()))),
                float(np.max(np.abs(old_pred.augmented.to_numpy()-reproduced.augmented.to_numpy()))),
                float(np.max(np.abs(old_pred.ridge_base.to_numpy()-prior.ridge_base.to_numpy()))))
    if maxdiff>1e-12:
        raise AssertionError("prior model predictions changed")
    extension=select_extension(cp)
    complete,ca,missing=availability_preflight(extension,tables)
    paired,_=attach_macro(complete,tables)
    full_pred=predict(extension,{k:v for k,v in models.items() if k!="augmented"})
    pred=predict(paired,models)
    if not full_pred.loc[full_pred.signal_date.isin(pred.signal_date),KEY].reset_index(drop=True).equals(pred[KEY].reset_index(drop=True)):
        raise AssertionError("paired keys differ from full reference")
    if not np.array_equal(full_pred.loc[full_pred.signal_date.isin(pred.signal_date),"baseline"],pred.baseline):
        raise AssertionError("matched baseline predictions changed")
    mutated=paired.copy()
    mutated["target_vol"]+=10
    if not np.array_equal(predict(mutated,models)[MODELS],pred[MODELS]):
        raise AssertionError("outcome affected forecast")
    replay,_=attach_macro(cp.loc[cp.signal_date.ge(CUTOFF)&cp.signal_date.lt(pd.Timestamp("2024-12-01"))],tables)
    replay_pred=predict(replay,models)
    old_idx=old.set_index(KEY)
    replay_idx=replay.set_index(KEY)
    cols=CONTROL+MACRO+["target_vol"]
    # Historical overlap diagnostic only; do not replace fitting inputs.
    daily={"industry":drift(fi,ci.loc[:"2024-12-31"]),"factors":drift(ff,cf.loc[:"2024-12-31"])}
    result={"protocol_sha256":PROTOCOL_SHA256,"amendment_sha256":AMENDMENT_SHA256,
            "strict_original_protocol_status":"blocked_missing_exact_lag_same_vintage",
            "excluded_origins":missing[["signal_date","feature","source_vintage_label","observation_period","exact_lag_period","feature_status"]].to_dict("records"),"ciz_archive":hoursafe_source_meta(),
            "ciz_vintage":CIZ_VINTAGE,"ciz_retrieval_utc":CIZ_RETRIEVED,
            "package_versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__},
            "train_rows":len(train),"training_latest_target_end":str(train.target_end.max().date()),
            "first_origin":str(full_pred.signal_date.min().date()),"last_origin":str(full_pred.signal_date.max().date()),
            "last_target":str(full_pred.target_end.max().date()),"extension_rows":len(full_pred),
            "extension_months":full_pred.signal_month.nunique(),"full_reference_scores":scores(full_pred),
            "matched_rows":len(pred),"matched_months":pred.signal_month.nunique(),
            "matched_scores":scores(pred),"paired_effect":loss_effect(pred),
            "descriptive_calendar_intervals":gapped_bootstrap(full_pred,pred),
            "by_origin_year":{str(y):{"n":len(g),"scores":scores(g),"paired_effect":loss_effect(g)} for y,g in pred.groupby(pred.signal_date.dt.year)},
            "drift":{"daily":daily,"old_holdout_panel":drift(old_idx[cols],replay_idx[cols]),
                     "old_fiz_scores":scores(old_pred),"ciz_replay_scores":scores(replay_pred),
                     "old_fiz_rows":len(old_pred),"ciz_replay_rows":len(replay_pred)},
            "original_prediction_max_abs_difference":maxdiff,"extension_outcome_mutation_invariant":True}
    output.mkdir(parents=True,exist_ok=True)
    pred.to_csv(output/"matched_predictions.csv",index=False)
    full_pred.to_csv(output/"full_reference_predictions.csv",index=False)
    ca.to_csv(output/"extension_macro_availability.csv",index=False)
    (output/"temporal_extension_results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fiz-dir",type=Path,default=Path("public_demo_data"))
    p.add_argument("--ciz-dir",type=Path,default=Path("data/temporal_extension"))
    p.add_argument("--macro-dir",type=Path,default=Path("data/macro_vintages"))
    p.add_argument("--output",type=Path,default=Path("results_temporal_extension"))
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    print(json.dumps(run(a.fiz_dir,a.ciz_dir,a.macro_dir,a.output,a.download),indent=2))


if __name__=="__main__":
    main()

