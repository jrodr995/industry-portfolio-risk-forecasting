"""Synthetic covariance and portfolio-risk invariants."""
import numpy as np
import pandas as pd
import pytest

from covariance_risk_demo import (
    ASSETS,MODELS,WEIGHTS,build_covariance_audit,centered_covariance,covariance_to_corr,
    ewma_history,forecast_matrices,paired_bootstrap,portfolio_scores,portfolio_variance,
    risk_decomposition,validate_covariance,
)


def test_centered_covariance_psd_and_exact_diagonal():
    r=np.random.default_rng(7).normal(0,.01,(63,10))
    m=centered_covariance(r)
    assert np.diag(m)==pytest.approx(r.var(axis=0)*252)
    assert validate_covariance(m)[0]>0
    assert np.diag(covariance_to_corr(m))==pytest.approx(np.ones(10))
    broken=m.copy();broken[0,1]+=1
    with pytest.raises(ValueError,match="asymmetric"):
        validate_covariance(broken)
    with pytest.raises(ValueError,match="non-PSD"):
        validate_covariance(-np.eye(10))
    assert validate_covariance(np.ones((10,10)))[1]


def test_forecast_causality_ewma_and_ridge_diagonal():
    r=np.random.default_rng(90).normal(0,.01,(110,10))
    altered=r.copy();altered[80:]*=20
    vol=np.linspace(.1,.4,10)
    a=ewma_history(r);b=ewma_history(altered)
    assert np.array_equal(a[:80],b[:80])
    m,w=forecast_matrices(r[17:80],vol,a[79])
    m2,w2=forecast_matrices(altered[17:80],vol,b[79])
    assert w==w2 and 0<=w<=1
    for name in MODELS:
        assert np.array_equal(m[name],m2[name])
        assert validate_covariance(m[name])[0]>=-1e-10
    assert np.diag(m["ridge_scaled_corr"])==pytest.approx(vol**2)
    assert a[0]==pytest.approx(np.outer(r[0],r[0])*252)
    assert a[1]==pytest.approx(.94*a[0]+.06*np.outer(r[1],r[1])*252)


def test_euler_weights_and_negative_components():
    for label,w in WEIGHTS.items():
        expected=(0,2) if label=="long_short" else (1,1)
        assert w.sum()==pytest.approx(expected[0])
        assert np.abs(w).sum()==pytest.approx(expected[1])
    load=np.array([1,2,3,4,20,6,7,8,9,10],float)
    m=np.outer(load,load)*.01+np.eye(10)*.001
    w=WEIGHTS["long_short"]
    d=risk_decomposition(m,w)
    assert d["sum_component"]==pytest.approx(np.sqrt(portfolio_variance(m,w)[0]))
    assert sum(x["fraction_of_portfolio_vol"] for x in d["contributions"].values())==pytest.approx(1)
    assert d["negative_components"]>0
    assert portfolio_variance(np.eye(10),WEIGHTS["equal_weight"])[0]==pytest.approx(.1)
    with pytest.raises(ValueError,match="undefined"):
        risk_decomposition(m,np.zeros(10))


def synthetic_rows():
    idx=pd.bdate_range("2024-06-03","2024-12-31")
    r=np.random.default_rng(19).normal(0,.01,(len(idx),10))
    f=pd.DataFrame(r,index=idx,columns=ASSETS)
    feature_end,origin,start,end=pd.to_datetime(["2024-10-31","2024-11-29","2024-12-02","2024-12-31"])
    target=f.loc[start:end].to_numpy().std(axis=0)*np.sqrt(252)
    rows=pd.DataFrame({"asset":ASSETS,"signal_date":origin,"feature_end":feature_end,
                       "target_start":start,"target_end":end,"signal_month":"2024-11",
                       "target_vol":target,"ridge_factors":np.linspace(.15,.2,10)})
    return f,rows


def test_matrix_panel_targets_match_and_outcome_mutations_leave_forecasts():
    f,rows=synthetic_rows()
    a,p,_,d=build_covariance_audit(f,rows)
    assert len(a)==4 and len(p)==12
    changed=f.copy()
    changed.loc[changed.index>rows.feature_end.iloc[0]]*=2
    altered=rows.copy();altered["target_vol"]*=2
    _,p2,_,d2=build_covariance_audit(changed,altered)
    assert np.allclose(p.predicted_variance,p2.predicted_variance,atol=1e-14,rtol=0)
    for label in d:
        assert d[label]["volatility"]==pytest.approx(d2[label]["volatility"],abs=1e-14)
        for asset in ASSETS:
            assert d[label]["contributions"][asset]==pytest.approx(d2[label]["contributions"][asset],abs=1e-14)
    with pytest.raises(ValueError,match="diagonal"):
        build_covariance_audit(changed,rows)
    with pytest.raises(ValueError,match="incomplete"):
        build_covariance_audit(f,rows.iloc[:-1])
    with pytest.raises(ValueError,match="chronology"):
        build_covariance_audit(f,rows.assign(feature_end=rows.signal_date))
    with pytest.raises(ValueError,match="boundaries"):
        build_covariance_audit(f,rows.assign(target_end=pd.Timestamp("2024-12-30")))


def test_paired_blocks_and_portfolio_scores_have_exact_optimum():
    records=[];portfolios=[]
    for period in pd.period_range("2018-01","2018-12",freq="M"):
        for model in MODELS:
            records.append({"signal_month":str(period),"model":model,"frobenius":1 if model=="trailing63" else 0})
            portfolios.append(dict(signal_month=str(period),model=model,portfolio="equal_weight",
                                   realized_variance=.04,predicted_variance=.01 if model=="trailing63" else .04,
                                   actual_roundoff=False,prediction_roundoff=False))
    matrices=pd.DataFrame(records);p=pd.DataFrame(portfolios)
    out=paired_bootstrap(matrices,p,reps=40)
    assert out["frobenius"]["ledoit_wolf"]["interval"]==pytest.approx([-1,-1])
    assert out==paired_bootstrap(matrices,p,reps=40)
    s=portfolio_scores(p)["equal_weight"]["ledoit_wolf"]
    assert s["vol_mae"]==s["vol_rmse"]==s["variance_mse"]==s["qlike"]==0
    assert s["calibration_ratio"]==1
    with pytest.raises(ValueError,match="calendar"):
        paired_bootstrap(matrices.loc[matrices.signal_month.ne("2018-04")],
                         p.loc[p.signal_month.ne("2018-04")],reps=40)

