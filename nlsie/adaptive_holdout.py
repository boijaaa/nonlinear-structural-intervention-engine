"""Evaluate the frozen v0.4 predictor and thresholds on disjoint unseen graphs."""
import argparse
import json
from pathlib import Path
import numpy as np
from .adaptive import Ridge, FEATURE_SETS, resistance
from .adaptive_benchmark import make_record, evaluate_test, summarize
from .benchmark import write_csv
from .temporal import CONDITIONS

def evaluate_frozen(source,start_seed,cases,out):
    source=Path(source);out=Path(out)
    if cases<3 or start_seed<0 or out.resolve()==source.resolve():
        raise ValueError("invalid holdout configuration")
    prior=json.loads((source/"report.json").read_text())
    used=set(s for split in prior["design"]["split_seeds"].values() for s in split)
    seeds=list(range(start_seed,start_seed+cases))
    if used.intersection(seeds):raise ValueError("holdout overlaps prior split")
    raw=json.loads((source/"models.json").read_text())
    models={};thresholds={}
    for n in FEATURE_SETS:
        a=raw[n]
        if tuple(a["blocks"])!=FEATURE_SETS[n]:raise ValueError("feature schema mismatch")
        models[n]=Ridge(np.array(a["mean"]),np.array(a["scale"]),np.array(a["coefficients"]),a["intercept"])
        thresholds[n]=a["stopping_threshold"]
    rows=[];probes=[];diag=[]
    for s in seeds:
        rec=make_record(s,False)
        rows.extend(evaluate_test(rec,models,thresholds))
        probes.extend(dict(condition=rec["condition"],**r) for r in rec["cal"].rows)
        _,c=resistance(rec["cal"].single)
        diag.append(dict(graph_seed=s,condition=rec["condition"],
                         resistance_censored=float(c.mean()),
                         mean_signed_interaction=float(np.nanmean(rec["cal"].pair_signed))))
    result,comparisons=summarize(rows,start_seed)
    strata={}
    for c in CONDITIONS:
        group=[r for r in rows if r["condition"]==c]
        if group:strata[c]=summarize(group,start_seed)[0]
    report={"design":{"test_graphs":cases,"holdout_seeds":seeds,"training_repeated":False,
                      "thresholds_unchanged":True,"previous_splits_disjoint":True},
            "diagnostics":{"mean_resistance_censored":float(np.mean([d["resistance_censored"] for d in diag]))},
            "results":result,"strata":strata,"paired_exploratory_comparisons":comparisons}
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"selections.csv",rows);write_csv(out/"calibration_probes.csv",probes);write_csv(out/"diagnostics.csv",diag)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("runs/adaptive"))
    p.add_argument("--start-seed",type=int,default=80000)
    p.add_argument("--cases",type=int,default=90)
    p.add_argument("--out",type=Path,default=Path("runs/adaptive_holdout"))
    a=p.parse_args()
    print(json.dumps(evaluate_frozen(a.source,a.start_seed,a.cases,a.out),indent=2))
if __name__=="__main__":main()
