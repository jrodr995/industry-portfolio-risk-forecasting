"""Offline-only tests for orchestration and numerical validation boundaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import risk_lab as lab


def test_claim_exact_and_tolerance_fail_closed():
    assert lab.exact(3,3,"count")["actual"]==3
    assert lab.close(.10+1e-7,.10,"MAE")["actual"]==pytest.approx(.1000001)
    with pytest.raises(lab.ValidationError,match="mismatch"):
        lab.exact(True,1,"count")
    with pytest.raises(lab.ValidationError,match="numeric"):
        lab.close(float("nan"),.1,"MAE")
    with pytest.raises(lab.ValidationError,match="numeric"):
        lab.close(.11,.1,"MAE")
    with pytest.raises(lab.ValidationError,match="missing"):
        lab.get({},("missing",))


def test_json_rejects_duplicate_or_nonfinite(tmp_path):
    p=tmp_path/"x.json"
    for invalid in ('{"a":1,"a":2}','{"a":NaN}','not json'):
        p.write_text(invalid)
        with pytest.raises(lab.ValidationError):
            lab.read_json(p)
    p.write_text('{"a":1}')
    assert lab.read_json(p)=={"a":1}


def test_download_explicit_and_stock_never_implicit(tmp_path):
    for name in lab.CORE+("environmental",):
        off=lab.plan(name,tmp_path,tmp_path,tmp_path/"stock.parquet",False)
        on=lab.plan(name,tmp_path,tmp_path,tmp_path/"stock.parquet",True)
        assert "--download" not in off.arguments
        assert ("--download" in on.arguments)==(name!="synthetic")
    for name in ("stock","stock_uncertainty"):
        step=lab.plan(name,tmp_path,tmp_path,tmp_path/"stock.parquet",True)
        assert "--cache" in step.arguments and "--download" not in step.arguments
    with pytest.raises(lab.ValidationError,match="existing pinned"):
        lab.source_manifest("stock",tmp_path,None,True)
    p=tmp_path/"stock.parquet";p.write_bytes(b"wrong")
    with pytest.raises(lab.ValidationError,match="hash mismatch"):
        lab.source_manifest("stock",tmp_path,p,True)
    with pytest.raises(lab.ValidationError,match="missing pinned"):
        lab.source_manifest("core",tmp_path,None,False)
    requested=lab.source_manifest("core",tmp_path,None,True)
    assert len(requested)==7 and all(x["status"]=="download_requested" for x in requested.values())


def test_output_no_overwrite_and_offline_suite(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr(lab,"preflight",lambda suite,allow_drift: {"version_issues":[]})
    def fake(label,args,download=False):
        calls.append((label,args,download))
        return {"name":label,"exit_code":0,"tests_passed":7}
    monkeypatch.setattr(lab,"execute",fake)
    destination=tmp_path/"fresh"
    state=lab.run("tests",tmp_path,destination)
    assert state["status"]=="passed"
    assert state["source_hashes"]=={} and state["numerical_claims"]=={}
    assert calls==[("offline_tests",["-m","pytest","-q","-p","no:cacheprovider"],False)]
    assert lab.read_json(destination/"risk_lab_summary.json")["steps"][0]["tests_passed"]==7
    with pytest.raises(lab.ValidationError,match="fresh"):
        lab.run("tests",tmp_path,destination)
    with pytest.raises(lab.ValidationError,match="do not permit"):
        lab.run("tests",tmp_path,tmp_path/"other",download=True)


def test_failed_child_never_echoes_untrusted_logs(monkeypatch):
    def fail(*args,**kwargs):
        return SimpleNamespace(returncode=1,stdout=b"private example",stderr=b"private detail")
    monkeypatch.setattr(lab.subprocess,"run",fail)
    with pytest.raises(lab.ValidationError,match=r"step failed \(exit 1\)") as exc:
        lab.execute("step",["example.py"])
    assert "private" not in str(exc.value)


def test_source_hash_gate_before_child_execution(tmp_path,monkeypatch):
    monkeypatch.setattr(lab,"preflight",lambda *_: {"version_issues":[]})
    monkeypatch.setattr(lab,"execute",lambda *_: pytest.fail("execution must not reach child"))
    out=tmp_path/"fresh"
    with pytest.raises(lab.ValidationError,match="missing pinned"):
        lab.run("core",tmp_path,out)
    assert lab.read_json(out/"risk_lab_summary.json")["status"]=="failed"


def test_metric_validation_exact_rows_and_rounding(tmp_path):
    p=tmp_path/"metrics.csv"
    p.write_text("phase,asset,model,n,mae,rmse\nfrozen_holdout,ALL,reftest,10,.1234567,.2\n")
    checks=lab.metrics_claims(p,{"phase":"frozen_holdout","asset":"ALL"},{"reftest":(10,.123457,.2)})
    assert len(checks)==3
    p.write_text(p.read_text()+"frozen_holdout,ALL,reftest,10,.1234567,.2\n")
    with pytest.raises(lab.ValidationError,match="duplicate"):
        lab.metrics_claims(p,{"phase":"frozen_holdout","asset":"ALL"},{"reftest":(10,.123457,.2)})


def test_preflight_reports_version_mismatch_and_explicit_drift(tmp_path,monkeypatch):
    (tmp_path/"requirements-lock.txt").write_text("numpy==1.0\n")
    (tmp_path/"requirements-foundation.txt").write_text("")
    monkeypatch.setattr(lab,"ROOT",tmp_path)
    monkeypatch.setattr(lab.importlib.metadata,"version",lambda package:"1.0")
    monkeypatch.setattr(lab.importlib,"import_module",lambda name:SimpleNamespace(__version__="1.1"))
    with pytest.raises(lab.VersionMismatch) as exc:
        lab.preflight("tests")
    assert exc.value.report["runtime_versions"]["numpy"]=="1.1"
    assert exc.value.report["distribution_versions"]["numpy"]=="1.0"
    allowed=lab.preflight("tests",allow_drift=True)
    assert allowed["version_issues"]

