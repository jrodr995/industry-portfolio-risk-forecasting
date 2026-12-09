"""Synthetic invariants for archive-separated fixed evaluation."""
import numpy as np
import pandas as pd
import pytest

from temporal_extension_demo import (
    CIZ_VINTAGE, FEATURES, MODELS, drift, fit_fiz, parse_ciz, predict, select_extension,
)
from public_factor_demo import INDUSTRIES, FACTORS, build_aggregate_panel


def test_ciz_parser_exact_metadata_and_value_weighted_section():
    header=","+",".join(INDUSTRIES)
    row="20250102,"+",".join(["1"]*10)
    raw=(f"created using the {CIZ_VINTAGE} CRSP database.\n\n"
         f"Average Value Weighted Returns -- Daily\n{header}\n{row}\n\n"
         f"Average Equal Weighted Returns -- Daily\n{header}\n{row.replace(',1',',2')}\n").encode()
    x=parse_ciz(raw,"industry")
    assert x.shape==(1,10)
    assert np.allclose(x,.01)
    with pytest.raises(ValueError,match="vintage"):
        parse_ciz(raw.replace(CIZ_VINTAGE.encode(),b"202412"),"industry")
    with pytest.raises(ValueError,match="calendar"):
        parse_ciz(raw.replace(row.encode(),(row+"\n"+row).encode(),1),"industry")


def panel():
    rng=np.random.default_rng(22)
    rows=[]
    cols=list(dict.fromkeys(c for cs in FEATURES.values() for c in cs))
    for period in pd.period_range("1990-04","2026-08",freq="M"):
        for asset in INDUSTRIES:
            rows.append(dict(asset=asset,signal_month=str(period),
                signal_date=period.end_time.normalize(),feature_end=(period-1).end_time.normalize(),
                target_start=(period+1).start_time.normalize(),target_end=(period+1).end_time.normalize(),
                target_vol=rng.uniform(.1,.6),**{f:rng.random() for f in cols}))
    p=pd.DataFrame(rows)
    p.loc[p.target_end.eq("2017-12-31"),"target_end"]=pd.Timestamp("2017-12-29")
    return p


def test_training_frozen_targets_and_future_predictors_do_not_change_earlier_forecast():
    p=panel()
    models,train=fit_fiz(p)
    assert len(train)==3320
    ext=select_extension(p)
    pi=predict(ext,models)
    altered=p.copy()
    mask=altered.target_end.ge("2018-01-01")
    altered.loc[mask,"target_vol"]+=5
    altered.loc[altered.signal_date.gt("2025-01-31"),FEATURES["augmented"]]+=7
    model2,_=fit_fiz(altered)
    pi2=predict(select_extension(altered),model2)
    assert np.array_equal(pi.loc[pi.signal_month.eq("2025-01"),MODELS],pi2.loc[pi2.signal_month.eq("2025-01"),MODELS])
    with pytest.raises(ValueError,match="incomplete"):
        select_extension(p.loc[p.signal_month.ne("2025-04")])
    with pytest.raises(ValueError,match="retrospective"):
        predict(ext.assign(retrospective_value=0),models)


def test_future_daily_mutation_does_not_change_earlier_features():
    rng=np.random.default_rng(8)
    idx=pd.bdate_range("2024-01-01","2025-12-31")
    i=pd.DataFrame(rng.normal(0,.01,(len(idx),10)),index=idx,columns=INDUSTRIES)
    f=pd.DataFrame(rng.normal(0,.01,(len(idx),4)),index=idx,columns=FACTORS)
    original=build_aggregate_panel(i,f)
    i.loc[i.index>"2025-02-28"]*=2
    f.loc[f.index>"2025-02-28"]*=3
    changed=build_aggregate_panel(i,f)
    cols=FEATURES["baseline"]
    pd.testing.assert_frame_equal(original.loc[original.signal_date.le("2025-02-28"),cols],
                                  changed.loc[changed.signal_date.le("2025-02-28"),cols])


def test_overlap_drift_reports_unmatched_keys():
    a=pd.DataFrame({"f":[1.,2.]},index=[0,1])
    b=pd.DataFrame({"f":[3.,4.]},index=[1,2])
    out=drift(a,b)
    assert out["common_rows"]==out["fiz_only_rows"]==out["ciz_only_rows"]==1
    assert out["fields"]["f"]["mean_abs_difference"]==1


def test_gapped_bootstrap_preserves_calendar_missingness():
    from temporal_extension_demo import gapped_bootstrap
    p=select_extension(panel())
    p["baseline"]=p.target_vol+.1
    p["augmented"]=p.target_vol+.2
    paired=p.loc[~p.signal_month.isin(["2026-02","2026-03","2026-04"])]
    out=gapped_bootstrap(p,paired,reps=100)
    for interval in out["intervals"].values():
        assert interval==pytest.approx([.1,.1])
    lo,hi=out["complete_months_per_draw_range"]
    assert 0<lo<hi<=20
    assert out==gapped_bootstrap(p,paired,reps=100)
    with pytest.raises(ValueError,match="matched coverage"):
        gapped_bootstrap(p,paired.iloc[:-1],reps=100)


def test_availability_preflight_excludes_exact_known_origins(monkeypatch):
    import temporal_extension_demo as extension
    p=select_extension(panel())
    p.loc[p.signal_month.eq("2026-02"),"signal_date"]=pd.Timestamp("2026-02-27")
    def fake(table,feat,origin):
        missing=origin.isoformat() in ["2026-02-27","2026-03-31","2026-04-30"] and feat.name=="unemployment_change_3m_pp"
        return {"feature_status":"missing_exact_lag_same_vintage" if missing else "available",
                "feature":feat.name,"signal_date":origin.isoformat()}
    monkeypatch.setattr(extension,"select_asof",fake)
    complete,audit,missing=extension.availability_preflight(p,{k:None for k in ["RUC","ROUTPUT","IPT"]})
    assert len(complete)==170 and len(audit)==80 and len(missing)==3
    assert not complete.signal_month.isin(["2026-02","2026-03","2026-04"]).any()

