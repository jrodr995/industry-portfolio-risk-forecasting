"""Synthetic numerical and information-boundary safeguards."""
import numpy as np
import pandas as pd
import pytest

from har_garch_demo import (
    FLOOR,HAR,MODELS,attach_har,fit_har,fit_garch,filter_variance,
    garch_target_variance,predict_garch,predict_har,qlike,qlike_bootstrap,validate_garch,
)
from public_factor_demo import INDUSTRIES,FACTORS,build_aggregate_panel


def test_garch_filter_and_projection_against_manual_recursion():
    params=(.1,.1,.8);r=np.array([1.,2.,-3.])
    h=filter_variance(r,params,2.)
    assert h==pytest.approx([2.,1.8,1.94])
    manual=[];v=.1+.1*9+.8*h[-1]
    for step in range(1,43):
        if step>=22: manual.append(v)
        v=.1+.9*v
    assert garch_target_variance(r[-1],h[-1],params)==pytest.approx(np.mean(manual)*252/10000)
    with pytest.raises(ValueError,match="nonstationary"):
        validate_garch((.1,.2,.9))
    with pytest.raises(ValueError,match="invalid"):
        filter_variance([1.,np.nan],params,2.)


def test_garch_fit_frozen_when_future_returns_mutate():
    rng=np.random.default_rng(38)
    idx=pd.bdate_range("2010-01-01","2018-12-31")
    r=pd.Series(rng.normal(0,.01,len(idx)),index=idx)
    params,initial,_=fit_garch(r)
    changed=r.copy()
    changed.loc[changed.index>"2018-05-31"]*=10
    p2,i2,_=fit_garch(changed)
    assert params==pytest.approx(p2,abs=0)
    assert initial==i2
    rows=pd.DataFrame({"feature_end":pd.to_datetime(["2018-02-28","2018-05-31"])})
    assert np.array_equal(predict_garch(r,rows,params,initial),predict_garch(changed,rows,p2,i2))
    with pytest.raises(ValueError,match="degenerate"):
        fit_garch(r*0)


def test_har_features_strictly_prior_and_train_boundary():
    rng=np.random.default_rng(91)
    idx=pd.bdate_range("2010-01-01","2018-12-31")
    i=pd.DataFrame(rng.normal(0,.01,(len(idx),10)),index=idx,columns=INDUSTRIES)
    f=pd.DataFrame(rng.normal(0,.01,(len(idx),4)),index=idx,columns=FACTORS)
    panel=build_aggregate_panel(i,f)
    j=attach_har(panel,i)
    old=i.copy();i.loc[i.index>"2018-03-30"]*=10
    changed=attach_har(panel,i)
    eligible=j.feature_end.le("2018-03-30")
    pd.testing.assert_frame_equal(j.loc[eligible,HAR],changed.loc[eligible,HAR])
    train=j.loc[j.signal_date.lt("2018-01-01")&j.target_end.lt("2018-01-01")]
    model,smear=fit_har(train)
    a,n=predict_har(model,smear,j.loc[j.signal_date.ge("2018-01-01")])
    assert (a>0).all() and n>=0
    with pytest.raises(ValueError,match="boundary"):
        fit_har(j)
    # Verify exact 5-day values of one original close-to-close feature.
    row=j.iloc[-1];v=old[row.asset].loc[:row.feature_end].tail(5).pow(2).mean()*252
    assert row.log_rv5==pytest.approx(np.log(v))


def test_qlike_properties_and_calendar_blocks():
    assert qlike([.1,.03],[.1,.03])==pytest.approx([0,0])
    assert qlike([.1],[.2])[0]>0
    assert qlike([.1],[.2])==pytest.approx(qlike([10],[20]))
    assert qlike([0],[0])==pytest.approx([0])
    with pytest.raises(ValueError,match="invalid"):
        qlike([-1],[1])
    rows=[]
    for p in pd.period_range("2018-01","2018-12",freq="M"):
        for asset in INDUSTRIES:
            rows.append(dict(asset=asset,signal_date=p.end_time.normalize(),signal_month=str(p),
                             target_vol=.1,**{k:(.1 if k=="ridge_factors" else .2) for k in MODELS}))
    frame=pd.DataFrame(rows)
    result=qlike_bootstrap(frame,reps=40)
    true=qlike([.01],[.04])[0]
    assert result["har_inspired"]["interval"]==pytest.approx([true,true])
    assert result["ridge_factors"]["interval"]==pytest.approx([0,0])
    with pytest.raises(ValueError,match="calendar"):
        qlike_bootstrap(frame.loc[frame.signal_month.ne("2018-04")],reps=40)


def test_har_holdout_target_mutation_preserves_fit_and_predictions():
    rng=np.random.default_rng(77)
    dates=pd.date_range("2010-01-31","2018-12-31",freq="ME")
    p=pd.DataFrame({"signal_date":dates,"target_end":dates+pd.offsets.MonthEnd(1),
                    "target_vol":rng.uniform(.1,.4,len(dates)),
                    **{col:rng.normal(-3,.4,len(dates)) for col in HAR}})
    train=p.signal_date.lt("2018-01-01")&p.target_end.lt("2018-01-01")
    test=p.signal_date.ge("2018-01-01")
    m,a=fit_har(p.loc[train])
    changed=p.copy()
    changed.loc[~train,"target_vol"]*=3
    n,b=fit_har(changed.loc[train])
    assert a==b and np.array_equal(m.coef_,n.coef_)
    assert np.array_equal(predict_har(m,a,p.loc[test])[0],predict_har(n,b,changed.loc[test])[0])

