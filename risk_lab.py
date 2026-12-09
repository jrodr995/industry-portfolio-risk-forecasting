"""Reproduce documented risk-lab experiments and validate published numerical claims.

Defaults to offline unit tests. No package installation. Data retrieval is opt-in.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STOCK_CACHE_SHA256 = "f2192cf0d8bf22e4cb199abd9106fa2cc347eafec02a2a56db496d520222d1e9"
STOCK_REQUIREMENTS = {"pyarrow":"26.0.1","huggingface-hub":"2.6.0","fsspec":"2026.9.0"}
CORE = ("synthetic","historical","macro_vintage","macro_augmentation","temporal_extension","har_garch","covariance")
SUITES = {
    "tests": (), "core": CORE, "environmental": ("environmental",),
    "stock": ("stock","stock_uncertainty"), "all": CORE + ("environmental","stock","stock_uncertainty"),
}
RT_MODULES = {"numpy":"numpy","pandas":"pandas","scipy":"scipy","scikit-learn":"sklearn",
              "openpyxl":"openpyxl","pyxlsb":"pyxlsb","pytest":"pytest","pyarrow":"pyarrow"}


class ValidationError(RuntimeError):
    """Sanitized failure: do not expose subprocess stderr or data values."""


class VersionMismatch(ValidationError):
    def __init__(self,report):
        super().__init__("version mismatch; use exact lock or explicitly --allow-version-drift")
        self.report=report


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_lock(path):
    pins={}
    for line in path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line or line.startswith("#"):
            continue
        if line.count("==")!=1:
            raise ValidationError("unsupported lockfile entry")
        package,version=line.split("==")
        if not package or not version or package in pins:
            raise ValidationError("invalid lockfile entry")
        pins[package]=version
    return pins


def preflight(suite,allow_drift=False):
    pins=read_lock(ROOT/"requirements-lock.txt")
    if suite in ("tests","core","environmental","all"):
        pins.update(read_lock(ROOT/"requirements-foundation.txt"))
    if suite in ("stock","all"):
        pins.update(STOCK_REQUIREMENTS)
    dist={}; runtime={}; issues=[]
    if sys.version_info[:2]!=(3,12):
        issues.append({"package":"python","expected":"3.12.x","actual":platform.python_version()})
    for package,expected in pins.items():
        try:
            dist[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise ValidationError(f"required package missing: {package}; install documented pins manually")
        if dist[package]!=expected:
            issues.append({"package":package,"expected":expected,"actual":dist[package]})
        if package in RT_MODULES:
            try:
                module=importlib.import_module(RT_MODULES[package])
            except Exception:
                raise ValidationError(f"required package import failed: {package}") from None
            val=getattr(module,"__version__",None)
            if isinstance(val,str):
                runtime[package]=val
                if val!=dist[package]:
                    issues.append({"package":package,"expected_distribution":dist[package],"runtime":val})
    report={"python":platform.python_version(),"os":platform.system(),"machine":platform.machine(),
            "expected_versions":pins,"distribution_versions":dist,"runtime_versions":runtime,"version_issues":issues}
    if issues and not allow_drift:
        raise VersionMismatch(report)
    return report


def clean_env(download):
    # Do not record environment variable contents. Children inherit environment to support
    # standard platform/library behavior; disable common telemetry and implicit HF retrieval.
    env=os.environ.copy()
    env.update({"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                "NUMEXPR_NUM_THREADS":"2","PYTHONDONTWRITEBYTECODE":"1","PYTHONNOUSERSITE":"1",
                "HF_HUB_OFFLINE":"1","HF_HUB_DISABLE_TELEMETRY":"1",
                "TRANSFORMERS_OFFLINE":"1","PYTHONHASHSEED":"0"})
    return env


def execute(label,args,download=False):
    proc=subprocess.run([sys.executable,*args],cwd=ROOT,env=clean_env(download),
                        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=False)
    if proc.returncode:
        # Child output can contain private paths or external error content. Do not echo it.
        raise ValidationError(f"{label} failed (exit {proc.returncode}); run its documented CLI for debugging")
    result={"name":label,"exit_code":proc.returncode}
    if label=="offline_tests":
        matches=re.findall(rb"(\d+) passed",proc.stdout)
        if not matches or int(matches[-1])<1:
            raise ValidationError("offline test count missing")
        result["tests_passed"]=int(matches[-1])
    return result


def exact(actual,expected,label):
    if type(actual)!=type(expected) or actual!=expected:
        raise ValidationError(f"claim mismatch: {label}")
    return {"claim":label,"expected":expected,"actual":actual,"tolerance":"exact"}


def close(actual,expected,label,atol=5e-6,rtol=1e-6):
    if isinstance(actual,bool) or not isinstance(actual,(int,float)) or not math.isfinite(actual) or not math.isclose(actual,expected,abs_tol=atol,rel_tol=rtol):
        raise ValidationError(f"numeric claim mismatch: {label}")
    return {"claim":label,"expected":expected,"actual":actual,"atol":atol,"rtol":rtol}


def get(doc,path):
    try:
        for key in path:
            doc=doc[key]
        return doc
    except (KeyError,IndexError,TypeError):
        raise ValidationError("missing expected output field") from None


def metrics_claims(path,selector,model_scores):
    with path.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    out=[]
    for model,(n,mae,rmse) in model_scores.items():
        matches=[r for r in rows if all(r.get(k)==v for k,v in selector.items()) and r.get("model")==model]
        if len(matches)!=1:
            raise ValidationError("missing or duplicate pooled metric")
        row=matches[0]
        try:
            out += [exact(int(row["n"]),n,model+".n"),close(float(row["mae"]),mae,model+".mae"),
                    close(float(row["rmse"]),rmse,model+".rmse")]
        except (ValueError,KeyError):
            raise ValidationError("malformed pooled metric") from None
    return out


def json_claims(doc,expected):
    out=[]
    for path,target in expected:
        val=get(doc,path)
        label=".".join(map(str,path))
        if isinstance(target,float):
            out.append(close(val,target,label,atol=1e-12 if target==0.0 else 5e-6))
        else:
            out.append(exact(val,target,label))
    return out


def read_json(path):
    def unique(pairs):
        d={}
        for key,val in pairs:
            if key in d:
                raise ValidationError("duplicate JSON key")
            d[key]=val
        return d
    try:
        return json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValidationError("nonfinite JSON value")))
    except (OSError,ValueError):
        raise ValidationError("missing or malformed JSON output") from None


def claims_for(name,directory):
    if name=="synthetic":
        d=read_json(directory/"run_metadata.json")
        return json_claims(d,[(("seed",),42),(("panel_rows",),2088),(("prediction_rows",),1422)])+metrics_claims(
            directory/"metrics.csv",{"phase":"frozen_holdout","sector":"ALL"},
            {"baseline_vol63":(396,.067217,.087710),"ridge_base":(396,.057690,.077197),
             "ridge_epa":(396,.056879,.076211),"tree_base":(396,.058181,.078016),
             "tree_epa":(396,.058284,.077618)})
    if name=="historical":
        d=read_json(directory/"run_metadata.json")
        return json_claims(d,[(("aligned_daily_dates",),8817),(("panel_rows",),4160),(("prediction_rows",),2990)])+metrics_claims(
            directory/"metrics.csv",{"phase":"frozen_holdout","asset":"ALL"},
            {"trailing63":(830,.080569,.142159),"ewma":(830,.075155,.136935),
             "ridge_base":(830,.067570,.124674),"ridge_factors":(830,.072327,.121981)})
    FILES={
        "macro_vintage":"macro_provenance.json","macro_augmentation":"macro_augmentation_results.json",
        "temporal_extension":"temporal_extension_results.json","har_garch":"har_garch_results.json",
        "covariance":"covariance_results.json","environmental":"coverage_and_provenance.json",
        "stock":"reference.json","stock_uncertainty":"uncertainty.json"}
    d=read_json(directory/FILES[name])
    expected={
        "macro_vintage":[(("asof_rows",),1248),(("revision_rows",),1248),
            *[(("observed_features",f,"available_signal_months"),312) for f in (
                "unemployment_rate_pct","unemployment_change_3m_pp","real_gdp_growth_qoq_annualized_pct","industrial_production_growth_yoy_pct")],
            (("observed_features","unemployment_rate_pct","mean_absolute_revision"),.0548076923),
            (("observed_features","unemployment_change_3m_pp","mean_absolute_revision"),.0939102564),
            (("observed_features","real_gdp_growth_qoq_annualized_pct","mean_absolute_revision"),1.1211793360),
            (("observed_features","industrial_production_growth_yoy_pct","mean_absolute_revision"),1.1848727583)],
        "macro_augmentation":[(("training_and_holdout","train_rows"),3320),
            (("training_and_holdout","holdout_rows"),830),(("baseline_max_abs_prediction_difference",),0.0),
            (("training_and_holdout","latest_train_target_end"),"2017-12-29"),
            (("training_and_holdout","last_holdout_target_end"),"2024-12-31"),
            (("holdout_target_mutation_invariant",),True),
            (("metrics","mae","baseline"),.0723268180),(("metrics","mae","augmented"),.0939784132),
            (("metrics","rmse","baseline"),.1219808849),(("metrics","rmse","augmented"),.1542156730)],
        "temporal_extension":[(("strict_original_protocol_status",),"blocked_missing_exact_lag_same_vintage"),
            (("extension_rows",),200),(("extension_months",),20),(("matched_rows",),170),(("matched_months",),17),
            (("training_latest_target_end",),"2017-12-29"),(("last_target",),"2026-09-30"),
            *[(("excluded_origins",i,"signal_date"),v) for i,v in enumerate(("2026-02-27","2026-03-31","2026-04-30"))],
            (("full_reference_scores","baseline","mae"),.0566706242),(("full_reference_scores","baseline","rmse"),.0870547446),
            (("matched_scores","baseline","mae"),.0597234803),(("matched_scores","augmented","mae"),.0586805089),
            (("matched_scores","baseline","rmse"),.0921184572),(("matched_scores","augmented","rmse"),.0923009044),
            (("drift","daily","industry","common_rows"),8817),(("drift","old_holdout_panel","common_rows"),830)],
        "har_garch":[(("train_rows",),3320),(("holdout_rows",),830),
            (("overall","models","garch11","qlike"),.6338572331),
            (("overall","models","ridge_factors","qlike"),.6819449769),
            (("overall","models","ridge_factors","vol_rmse"),.1219808849),
            (("overall","models","ridge_base","vol_mae"),.0675695765),
            (("overall","models","har_inspired","vol_mae"),.0709960801),
            (("overall","target_qlike_floor_count"),0),
            (("paired_qlike_vs_ridge_factors","garch11","mean_difference"),-.0480877438),
            (("paired_qlike_vs_ridge_factors","garch11","interval",0),-.1871824215),
            (("paired_qlike_vs_ridge_factors","garch11","interval",1),.0343295716)],
        "covariance":[(("months",),83),(("train_rows",),3320),
            (("matrix_scores","ridge_scaled_corr","frobenius"),.3790246111),
            (("matrix_scores","trailing63","frobenius"),.4579202038),
            (("matrix_scores","ledoit_wolf","frobenius"),.4430122504),
            (("portfolio_scores","equal_weight","ridge_scaled_corr","vol_rmse"),.114588),
            (("portfolio_scores","equal_weight","trailing63","vol_rmse"),.135194),
            (("portfolio_scores","equal_weight","ridge_scaled_corr","qlike"),1.158905),
            *[(("psd",m,"singular_count"),0) for m in ("realized","trailing63","ewma","ledoit_wolf","ridge_scaled_corr")],
            (("stress","stress_months"),3),(("fixed_example_2024_11","energy_concentrated","volatility"),.1237608543),
            (("paired_vs_trailing63","frobenius","ridge_scaled_corr","mean_difference"),-.0788955926),
            (("paired_vs_trailing63","frobenius","ridge_scaled_corr","interval",0),-.2229489140),
            (("paired_vs_trailing63","frobenius","ridge_scaled_corr","interval",1),-.0015197861)],
        "environmental":[(("model_eligible",),False),(("coverage_audit","candidate_issuers"),6),
            (("coverage_audit","direct_valid_facilities"),6470),(("coverage_audit","candidate_unique_direct_facilities"),150),
            (("coverage_audit","historical_model_eligible_rows"),0),
            (("coverage_audit","direct_linked_coverage_fraction"),.984698609)],
        "stock":[(("source_revision",),"dd1054254c4501776432caa6d7ce5ecd9586f6a9"),
            (("raw_rows",),5544521),(("train_rows",),1489722),(("test_rows",),819513),
            (("test_securities",),15175),(("holdout_missing_next_month",),4907),
            (("metrics","persistence","mae"),.0118512554),(("metrics","persistence","rmse"),.0407108239),
            (("metrics","ridge_characteristics","mae"),.0120870733),(("metrics","ridge_characteristics","rmse"),.0347699684)],
        "stock_uncertainty":[(("frozen_benchmark_reference_verified",),True),
            (("selected_cache_sha256",),STOCK_CACHE_SHA256),
            (("target_months",),95),(("monthly_observation_count_min",),7232),(("monthly_observation_count_max",),10402),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","mae","absolute_difference"),.0002358178),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","mae","absolute_difference_ci95",0),-.0003683719),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","mae","absolute_difference_ci95",1),.0006632058),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","rmse","absolute_difference"),-.0059408556),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","rmse","absolute_difference_ci95",0),-.0072214722),
            (("bootstrap","6","pooled","ridge_characteristics_minus_persistence","rmse","absolute_difference_ci95",1),-.0046702138)],
    }
    return json_claims(d,expected[name])


@dataclass(frozen=True)
class Step:
    script: str
    arguments: tuple[str,...]
    outputs: tuple[str,...]


def plan(name,cache,output,stock_cache,download):
    fiz=cache/"public_demo_data";macro=cache/"data/macro_vintages";ciz=cache/"data/temporal_extension"
    environmental=cache/"data/environmental_pilot"
    out=output/name
    flag=("--download",) if download else ()
    def args(*values): return tuple(str(v) for v in values)
    manifest={
        "synthetic":Step("experiment.py",args("--output",out,"--seed",42),("predictions.csv","fold_audit.csv","metrics.csv","run_metadata.json")),
        "historical":Step("public_factor_demo.py",args("--data-dir",fiz,"--output",out)+flag,("predictions.csv","fold_audit.csv","metrics.csv","run_metadata.json")),
        "macro_vintage":Step("macro_vintage_audit.py",args("--data-dir",macro,"--output",out)+flag,("asof_features.csv","revision_diagnostics_only.csv","macro_provenance.json")),
        "macro_augmentation":Step("macro_augmentation_demo.py",args("--industry-dir",fiz,"--macro-dir",macro,"--output",out)+flag,("paired_predictions.csv","macro_availability_audit.csv","macro_augmentation_results.json")),
        "temporal_extension":Step("temporal_extension_demo.py",args("--fiz-dir",fiz,"--ciz-dir",ciz,"--macro-dir",macro,"--output",out)+flag,("full_reference_predictions.csv","matched_predictions.csv","extension_macro_availability.csv","temporal_extension_results.json")),
        "har_garch":Step("har_garch_demo.py",args("--data-dir",fiz,"--output",out)+flag,("har_garch_predictions.csv","har_garch_results.json")),
        "covariance":Step("covariance_risk_demo.py",args("--data-dir",fiz,"--output",out)+flag,("matrix_loss_rows.csv","portfolio_loss_rows.csv","matrix_psd_audit.csv","covariance_results.json")),
        "environmental":Step("environmental_foundation.py",args("--data-dir",environmental,"--output",out)+flag,("issuer_candidates.csv","coverage_and_provenance.json")),
        "stock":Step("stock_risk_demo.py",args("--cache",stock_cache,"--output",out/"reference.json"),("reference.json",)),
        "stock_uncertainty":Step("stock_risk_uncertainty.py",args("--cache",stock_cache,"--reference",output/"stock/reference.json","--output",out/"uncertainty.json"),("uncertainty.json",)),
    }
    return manifest[name]


def source_manifest(suite,cache,stock_cache,download):
    """Validate existing source pins before any experiment; missing download-opt-in sources are recorded."""
    specs=[]
    if suite in ("core","all"):
        from public_factor_demo import SOURCES
        from macro_vintage_audit import SPECS
        from temporal_extension_demo import CIZ_HASH
        for key,(name,digest) in SOURCES.items():
            specs.append(("FIZ/"+key,cache/"public_demo_data"/name,digest))
            specs.append(("CIZ/"+key,cache/"data/temporal_extension"/name,CIZ_HASH[key]))
        for s in SPECS:
            specs.append(("RTDSM/"+s.code,cache/"data/macro_vintages"/s.filename,s.sha256))
    if suite in ("environmental","all"):
        from environmental_foundation import SOURCES
        for key,(name,url,digest) in SOURCES.items():
            specs.append(("EPA/"+key,cache/"data/environmental_pilot"/name,digest))
    if suite in ("stock","all"):
        if stock_cache is None or not stock_cache.is_file():
            raise ValidationError("stock suite requires an existing pinned --stock-cache; no implicit stock download")
        specs.append(("OSAP selected cache",stock_cache,STOCK_CACHE_SHA256))
    report={}
    for label,path,digest in specs:
        if not path.is_file():
            if not download or label.startswith("OSAP"):
                raise ValidationError(f"missing pinned source: {label}; use existing cache or explicit --download")
            report[label]={"expected_sha256":digest,"status":"download_requested"}
        else:
            if sha256(path)!=digest:
                raise ValidationError(f"source hash mismatch: {label}")
            report[label]={"expected_sha256":digest,"status":"verified"}
    return report


def validate_output_path(path):
    path=path.resolve()
    if path.exists():
        raise ValidationError("output must be a fresh directory; no previous results are overwritten")
    if path.is_relative_to(ROOT) and not path.relative_to(ROOT).parts[0].startswith("results"):
        raise ValidationError("repository output directory must begin with results (ignored)")
    return path


def write_summary(output,state):
    (output/"risk_lab_summary.json").write_text(json.dumps(state,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def run(suite,cache,output,stock_cache=None,download=False,allow_drift=False):
    output=validate_output_path(output)
    if suite=="tests" and download:
        raise ValidationError("offline tests do not permit --download")
    output.mkdir(parents=True)
    state={"suite":suite,"status":"running","download_requested":download,"test_scope":"offline synthetic pytest fixtures",
           "source_hashes":{},"steps":[],"numerical_claims":{},"environment":None,
           "runner_sha256":sha256(ROOT/"risk_lab.py"),
           "lockfile_sha256":{n:sha256(ROOT/n) for n in ("requirements-lock.txt","requirements-foundation.txt")},
           "started_utc":datetime.now(timezone.utc).isoformat(),"warning":"Numerical tolerances validate published claims; byte identity across different environments is not asserted."}
    try:
        state["environment"]=preflight(suite,allow_drift)
        state["source_hashes"]=source_manifest(suite,cache,stock_cache,download)
        if suite in ("tests","core","all"):
            state["steps"].append(execute("offline_tests",["-m","pytest","-q","-p","no:cacheprovider"]))
        for name in SUITES[suite]:
            step=plan(name,cache,output,stock_cache,download)
            directory=output/name
            directory.mkdir()
            item=execute(name,[step.script,*step.arguments],download)
            # Exact allowlist expected from the independent CLI, no private stdout persisted.
            if {p.name for p in directory.iterdir()}!=set(step.outputs):
                raise ValidationError(f"output file manifest mismatch: {name}")
            item["script_sha256"]=sha256(ROOT/step.script)
            item["outputs"]={f:{"sha256":sha256(directory/f),"bytes":(directory/f).stat().st_size} for f in step.outputs}
            state["steps"].append(item)
            state["numerical_claims"][name]=claims_for(name,directory)
            write_summary(output,state)
        state["source_hashes"]=source_manifest(suite,cache,stock_cache,False)
        state["status"]="passed"
    except ValidationError as e:
        if isinstance(e,VersionMismatch):
            state["environment"]=e.report
        state["status"]="failed";state["failure"]=str(e)
        raise
    except Exception:
        state["status"]="failed";state["failure"]="unexpected execution or output error; inspect local independent CLI"
        raise ValidationError(state["failure"]) from None
    finally:
        state["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_summary(output,state)
    return state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",choices=SUITES,default="tests")
    p.add_argument("--cache-root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,default=None,help="Fresh output directory (never overwritten)")
    p.add_argument("--stock-cache",type=Path,help="Existing exact selected stock parquet; no implicit retrieval")
    p.add_argument("--download",action="store_true",help="Opt in to missing public FIZ/CIZ/RTDSM/EPA archives; never stock")
    p.add_argument("--allow-version-drift",action="store_true",help="Explicitly permit version mismatch while still validating numerical claims")
    a=p.parse_args()
    output=a.output or ROOT/("results_risk_lab_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    try:
        state=run(a.suite,a.cache_root.resolve(),output,a.stock_cache.resolve() if a.stock_cache else None,a.download,a.allow_version_drift)
    except ValidationError as exc:
        print(f"Risk lab failed: {exc}",file=sys.stderr)
        return 1
    print(f"Risk lab passed: {len(state['steps'])} steps; {sum(map(len,state['numerical_claims'].values()))} numerical claims validated.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())

