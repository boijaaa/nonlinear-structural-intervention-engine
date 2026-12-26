"""Train/validation/held-out graph benchmark for adaptive intervention selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from .adaptive import (FEATURE_SETS, PROBE_COUNT, PROBE_COST, TOTAL_COST, FINAL_DOSE,
                       PROBE_HORIZON, PROBE_DOSES, RESISTANCE_RESPONSE, TIMES,
                       calibrate, trial, observe, features, matrix, fit, stop, resistance)
from .temporal import actual_outcomes, CONDITIONS, CANDIDATES, HORIZON
from .benchmark import write_csv

POLICIES=("random","base","time","resistance","interaction","time_resistance","full",
          "fixed_low_variability","zero_probe","hindsight")
QUANTILES=(.25,.40,.55,.70,.80,.90,.95)

def graph_condition(seed):
    return CONDITIONS[seed%len(CONDITIONS)]

def make_record(seed,with_truth):
    condition=graph_condition(seed)
    cal=calibrate(seed,condition)
    ep=trial(seed,seed*31+8000003,condition)
    obs=observe(ep)
    blocks=features(obs,cal)
    truth=actual_outcomes(ep,HORIZON) if with_truth else None
    return dict(seed=seed,condition=condition,cal=cal,obs=obs,blocks=blocks,truth=truth,ep=ep)

def train_models(train,validation):
    models={};thresholds={};validation_report={}
    y=np.concatenate([r["truth"]["impact"].ravel() for r in train])
    for name in FEATURE_SETS:
        x=np.concatenate([matrix(r["blocks"],name).reshape(-1,matrix(r["blocks"],name).shape[-1]) for r in train])
        model=fit(x,y)
        predictions=[model.predict(matrix(r["blocks"],name)) for r in validation]
        allmax=np.concatenate([p.max(axis=1) for p in predictions])
        thresholds_to_try=tuple(float(np.quantile(allmax,q)) for q in QUANTILES)
        values=[]
        for th in thresholds_to_try:
            # Entire validation graphs are separate from training graphs.
            picks=[stop(p,th) for p in predictions]
            values.append(float(np.mean([r["truth"]["impact"][i,j] for r,(i,j) in zip(validation,picks)])))
        winner=int(np.argmax(values))
        models[name]=model
        thresholds[name]=thresholds_to_try[winner]
        validation_report[name]={"quantiles":list(QUANTILES),"thresholds":list(thresholds_to_try),
                                  "validation_impact":values,"selected_threshold":thresholds[name]}
    return models,thresholds,validation_report

def select(rec,models,thresholds):
    """No true outcomes or plant parameters are accessed by this function.
    Scores are vectorized for efficiency; stop() reads successive time rows only.
    """
    blocks=rec["blocks"];obs=rec["obs"]
    pred={n:m.predict(matrix(blocks,n)) for n,m in models.items()}
    picks={n:stop(p,thresholds[n]) for n,p in pred.items()}
    rng=np.random.default_rng(rec["seed"]+37000001)
    picks["random"]=(int(rng.integers(len(TIMES))),int(rng.integers(len(CANDIDATES))))
    low=next((i for i,t in enumerate(TIMES) if obs.monitor[t]["phase"]=="squeeze"),len(TIMES)-1)
    picks["fixed_low_variability"]=(low,int(np.argmax(pred["base"][low])))
    picks["zero_probe"]=picks["base"] # base uses no calibration features
    return picks,pred

def evaluate_test(rec,models,thresholds):
    # Do not construct held-out labels until all online choices are frozen.
    picks,pred=select(rec,models,thresholds)
    truth=actual_outcomes(rec["ep"],HORIZON)
    best=np.unravel_index(np.argmax(truth["impact"]),truth["impact"].shape)
    picks["hindsight"]=tuple(map(int,best))
    cal=rec["cal"];rows=[]
    for name in POLICIES:
        i,j=picks[name]
        y=float(truth["impact"][i,j]);finaldose=float(truth["dose"][i,j])
        # Equal probe expenditure for primary ablations, even if a block is masked.
        probe_cost=0. if name=="zero_probe" else cal.cost
        dose=probe_cost+finaldose
        rows.append(dict(graph_seed=rec["seed"],condition=rec["condition"],policy=name,
                         intervention_time=int(TIMES[i]),action=CANDIDATES[j].name,
                         impact=y,switches=int(truth["switches"][i,j]),success=int(truth["switches"][i,j]>0),
                         retention_success=int(truth["retained"][i,j]>0),final_dose=finaldose,
                         probe_dose=probe_cost,probe_count=0 if name=="zero_probe" else len(cal.rows),
                         total_dose=dose,net_efficiency=y/max(dose,1e-12),
                         hindsight_regret=float(truth["impact"][best]-y)))
    return rows

def summarize(rows,seed):
    summary={}
    for name in POLICIES:
        group=[r for r in rows if r["policy"]==name]
        summary[name]={k:float(np.mean([r[k] for r in group])) for k in
                        ("impact","success","retention_success","total_dose","probe_count",
                         "net_efficiency","hindsight_regret","intervention_time")}
    rng=np.random.default_rng(seed)
    n=sum(r["policy"]=="full" for r in rows)
    ix=rng.integers(0,n,size=(2000,n))
    comparisons={}
    for metric in ("impact","success","net_efficiency"):
        a=np.array([r[metric] for r in rows if r["policy"]=="full"])
        for name in POLICIES:
            if name in ("full","hindsight"):continue
            b=np.array([r[metric] for r in rows if r["policy"]==name])
            diff=a-b
            comparisons[f"{metric}:full-minus-{name}"]={"mean":float(diff.mean()),
                "bootstrap95":np.quantile(diff[ix].mean(axis=1),[.025,.975]).tolist()}
    return summary,comparisons

def run(n_train,n_val,n_test,seed,out):
    if min(n_train,n_val,n_test)<3 or seed<0:raise ValueError("at least 3 graphs per split")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train_seeds=list(range(seed,seed+n_train))
    val_seeds=list(range(seed+10000,seed+10000+n_val))
    test_seeds=list(range(seed+20000,seed+20000+n_test))
    if len(set(train_seeds+val_seeds+test_seeds))!=n_train+n_val+n_test:
        raise ValueError("split overlap")
    train=[make_record(s,True) for s in train_seeds]
    val=[make_record(s,True) for s in val_seeds]
    models,thresholds,validation=train_models(train,val)
    rows=[];probe_rows=[];diagnostics=[]
    for s in test_seeds:
        rec=make_record(s,False)
        rows.extend(evaluate_test(rec,models,thresholds))
        cal=rec["cal"]
        probe_rows.extend(dict(condition=rec["condition"],**r) for r in cal.rows)
        r,c=resistance(cal.single)
        diagnostics.append(dict(graph_seed=s,condition=rec["condition"],calibration_dose=cal.cost,
                                resistance_censored=float(c.mean()),
                                mean_measured_signed_interaction=float(np.nanmean(cal.pair_signed)),
                                mean_measured_nonadditivity=float(np.nanmean(cal.pair_nonadditive)),
                                measured_pair_fraction=float(np.isfinite(cal.pair_signed).mean())))
    summary,comparisons=summarize(rows,seed+999)
    strata={}
    for condition in CONDITIONS:
        group=[r for r in rows if r["condition"]==condition]
        if group:strata[condition]=summarize(group,seed+999)[0]
    report={
        "design":{"train_graphs":n_train,"validation_graphs":n_val,"test_graphs":n_test,
                  "split_seeds":{"train":train_seeds,"validation":val_seeds,"test":test_seeds},
                  "label_counterfactuals_per_train_or_validation_graph":len(TIMES)*len(CANDIDATES),
                  "probe_count_per_graph":PROBE_COUNT,"calibration_l1_dose":PROBE_COST,
                  "deployment_l1_dose":FINAL_DOSE,"equal_budget_l1_dose":TOTAL_COST,
                  "resistance_probe_doses":list(PROBE_DOSES),"response_threshold":RESISTANCE_RESPONSE,
                  "probe_horizon":PROBE_HORIZON,"deployment_horizon":HORIZON,
                  "generator":"100-dimensional synthetic graphs; held-out graph seeds from same generator",
                  "condition_hidden":True,"graph_coefficients_hidden":True,
                  "note":"Two resettable calibration contexts. Offline synthetic label generation is extra work, excluded from held-out online dose. Not a real LLM or human cognition experiment."},
        "threshold_validation":validation,
        "diagnostics":{"mean_resistance_censored":float(np.mean([d["resistance_censored"] for d in diagnostics])),
                       "mean_measured_signed_interaction":float(np.mean([d["mean_measured_signed_interaction"] for d in diagnostics])),
                       "mean_measured_nonadditivity":float(np.mean([d["mean_measured_nonadditivity"] for d in diagnostics]))},
        "results":summary,"strata":strata,"paired_exploratory_comparisons":comparisons}
    write_csv(out/"selections.csv",rows);write_csv(out/"calibration_probes.csv",probe_rows);write_csv(out/"diagnostics.csv",diagnostics)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    (out/"models.json").write_text(json.dumps({n:{"blocks":list(FEATURE_SETS[n]),"mean":m.mean.tolist(),
       "scale":m.scale.tolist(),"coefficients":m.coefficients.tolist(),"intercept":m.intercept,
       "stopping_threshold":thresholds[n]} for n,m in models.items()},indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=int,default=90)
    p.add_argument("--validation",type=int,default=30)
    p.add_argument("--test",type=int,default=90)
    p.add_argument("--seed",type=int,default=50000)
    p.add_argument("--out",type=Path,default=Path("runs/adaptive"))
    a=p.parse_args()
    print(json.dumps(run(a.train,a.validation,a.test,a.seed,a.out),indent=2))

if __name__=="__main__":main()
