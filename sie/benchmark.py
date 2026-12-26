"""Reproducible synthetic nonlinear intervention benchmark."""
import argparse
from dataclasses import replace
import csv
import json
from pathlib import Path
import numpy as np
from .nonlinear import actions, make_case, rollout, metrics, interaction_gain, bistability_probe

POLICIES=("random","sie_v0_1","linearized","nonlinear_1step","no_interaction","no_energy","nonlinear_full")
def evaluate_case(seed,horizon,mismatch=0.):
    p,x=make_case(seed); aa=actions()
    nominal=metrics(rollout(p,x,aa,horizon),aa)
    perturb=np.random.default_rng(seed+9000000)
    actual = replace(p, theta=p.theta+perturb.normal(0,mismatch,4),
                     q=p.q*(1+perturb.normal(0,mismatch*3,p.q.shape)),
                     energy_gain=p.energy_gain*(1+perturb.normal(0,mismatch*3)))
    true=metrics(rollout(actual,x,aa,horizon),aa) if mismatch else nominal
    rng=np.random.default_rng(seed+1000000)
    old=p.old_explorer(x,horizon)
    scores={"sie_v0_1":np.array([old.evaluate(a).score for a in aa]),
            "nonlinear_full":nominal["score"],"nonlinear_1step":nominal["first_step"]}
    for mode in ("linearized","no_interaction","no_energy"):
        scores[mode]=metrics(rollout(p,x,aa,horizon,mode),aa)["score"]
    picks={method:int(np.argmax(score)) for method,score in scores.items()}
    picks["random"]=int(rng.integers(len(aa)))
    best=float(np.max(true["impact"])); max_switch=int(np.max(true["switches"]))
    rows=[]
    for method in POLICIES:
        i=picks[method]
        rows.append(dict(seed=seed,policy=method,action=aa[i].name,
                         dose=float(true["dose"][i]),impact=float(true["impact"][i]),
                         terminal=float(true["terminal"][i]),switches=int(true["switches"][i]),
                         switch_success=int(true["switches"][i]>0),
                         impact_regret=best-float(true["impact"][i]),
                         switch_opportunity=int(max_switch>0),
                         energy_delta=float(true["energy_delta"][i]),
                         regime_jaccard=float(true["regime_jaccard"][i])))
    candidates=[dict(seed=seed,action=a.name,**{k:float(v[i]) for k,v in true.items()},
                     **{f"prediction_{m}":float(v[i]) for m,v in scores.items()}) for i,a in enumerate(aa)]
    diag=dict(seed=seed,available_switches=max_switch,bistable_gates=bistability_probe(actual,x),
              mean_interaction=float(np.mean(interaction_gain(actual,x,horizon))))
    return rows,candidates,diag


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def benchmark(start_seed,cases,horizon,out,mismatch=0.):
    if cases<1 or not 5<=horizon<=100 or start_seed<0 or not 0<=mismatch<=.1:
        raise ValueError("cases >= 1, horizon 5..100, seed >=0 required")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]; cand=[]; diags=[]
    for seed in range(start_seed,start_seed+cases):
        a,b,c=evaluate_case(seed,horizon,mismatch); rows.extend(a);cand.extend(b);diags.append(c)
    summary={}
    for m in POLICIES:
        r=[row for row in rows if row["policy"]==m]
        op=[row for row in r if row["switch_opportunity"]]
        summary[m]={k:float(np.mean([row[k] for row in r])) for k in
                    ("impact","terminal","switches","switch_success","impact_regret","dose","regime_jaccard")}
        summary[m]["success_given_opportunity"]=float(np.mean([row["switch_success"] for row in op])) if op else None
        summary[m]["n"]=len(r)
    # Paired bootstrap intervals across seeds, not independent candidates.
    rng=np.random.default_rng(20261226)
    ix=rng.integers(0,cases,size=(2000,cases))
    comparisons={}
    for key in ("impact","switch_success"):
        full=np.array([r[key] for r in rows if r["policy"]=="nonlinear_full"])
        for m in POLICIES[:-1]:
            diff=full-np.array([r[key] for r in rows if r["policy"]==m])
            comparisons[f"{key}:full-minus-{m}"]={"mean":float(diff.mean()),
                "bootstrap95":np.quantile(diff[ix].mean(axis=1),[.025,.975]).tolist()}
    report={"design":{"start_seed":start_seed,"cases":cases,"horizon":horizon,"dimensions":100,
                      "candidates_per_case":len(actions()),"same_l1_dose":.1,
                      "full_model_has_exact_plant":mismatch==0,"parameter_mismatch_sd":mismatch,"noise":0,
                      "warning":"Designed synthetic graph family; not evidence of human cognition or natural phase transitions."},
            "old_energy_audit":{"upper_bound":float(.5+.5*np.log(100)),"old_threshold":3.8,"reachable":False},
            "diagnostics":{"cases_with_available_switch":sum(d["available_switches"]>0 for d in diags),
                           "mean_bistable_gates":float(np.mean([d["bistable_gates"] for d in diags])),
                           "mean_interaction":float(np.mean([d["mean_interaction"] for d in diags]))},
            "policies":summary,"paired_comparisons":comparisons}
    write_csv(out/"selections.csv",rows);write_csv(out/"candidates.csv",cand);write_csv(out/"diagnostics.csv",diags)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases",type=int,default=100)
    ap.add_argument("--start-seed",type=int,default=10000)
    ap.add_argument("--horizon",type=int,default=24)
    ap.add_argument("--mismatch",type=float,default=0.,help="Hidden perturbation of gate thresholds and interaction/energy parameters (0..0.1).")
    ap.add_argument("--out",type=Path,default=Path("runs/pilot"))
    a=ap.parse_args()
    print(json.dumps(benchmark(a.start_seed,a.cases,a.horizon,a.out,a.mismatch),indent=2))

if __name__=="__main__":
    main()
