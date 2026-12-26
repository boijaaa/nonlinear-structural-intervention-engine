"""CLI: matched temporal-intervention experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from .benchmark import write_csv
from .temporal import CONDITIONS,POLICIES,FIRST,LAST,HORIZON,WASHOUT,evaluate_episode

def run(cases,start_seed,horizon,out):
    if not 1<=cases<=10000 or start_seed<0 or not 5<=horizon<=40:
        raise ValueError("Invalid configuration")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];diags=[];trace=[]
    for condition in CONDITIONS:
        for seed in range(start_seed,start_seed+cases):
            a,b,c=evaluate_episode(seed,condition,horizon,keep_trace=seed<start_seed+3)
            rows.extend(a);diags.append(b);trace.extend(c)
    results={};comparisons={}
    rng=np.random.default_rng(904)
    ix=rng.integers(0,cases,size=(2000,cases))
    for cond in CONDITIONS:
        results[cond]={}
        for policy in POLICIES:
            group=[r for r in rows if r["condition"]==cond and r["policy"]==policy]
            results[cond][policy]={k:float(np.mean([r[k] for r in group])) for k in
                         ("t","triggered","in_vulnerable_window","impact","terminal","switches","success","retained","retention_success","dose","regret")}
        for metric in ("impact","success","in_vulnerable_window"):
            base=np.array([r[metric] for r in rows if r["condition"]==cond and r["policy"]=="squeeze"])
            for policy in ("random_time","instant_low_activity","current_forecast","breakout","structural_squeeze"):
                other=np.array([r[metric] for r in rows if r["condition"]==cond and r["policy"]==policy])
                d=base-other
                comparisons[f"{cond}:{metric}:squeeze-minus-{policy}"]={
                    "mean":float(d.mean()),"bootstrap95":np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()}
    report={"design":{"cases_per_condition":cases,"conditions":list(CONDITIONS),
                      "start_seed":start_seed,"horizon":horizon,"dimensions":100,
                      "eligible_times":[FIRST,LAST],"washout":WASHOUT,"candidate_count":10,"budget":1,"dose":.1,
                      "note":"Matched seeds across conditions; engineered coupling, independent and opposed controls; no training or real cognition data."},
            "diagnostics":{cond:{k:float(np.mean([d[k] for d in diags if d["condition"]==cond]))
                                 for k in ("squeeze_seen","breakout_seen","expansion_seen","structural_squeeze_seen","opportunity")}
                           for cond in CONDITIONS},
            "results":results,"paired_exploratory_comparisons":comparisons}
    write_csv(out/"selections.csv",rows);write_csv(out/"episodes.csv",diags);write_csv(out/"phase_examples.csv",trace)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=int,default=100)
    p.add_argument("--start-seed",type=int,default=20000)
    p.add_argument("--horizon",type=int,default=HORIZON)
    p.add_argument("--out",type=Path,default=Path("runs/temporal"))
    a=p.parse_args()
    print(json.dumps(run(a.cases,a.start_seed,a.horizon,a.out),indent=2))
if __name__=="__main__":main()
