"""Frozen codec selection, held-out structure retention, and source ambiguity."""
import argparse
import json
from pathlib import Path
import numpy as np
from .structural_memory import (REDUNDANCY,BUDGETS,POLICIES,make_case,evaluate_case,noninjective_pair)
from .benchmark import write_csv

KEYS=("bytes","rule_recall","topology_recall","rule_wrong","rule_missing","output_accuracy",
      "output_abstain","intervention_success","feasible_success","none_accuracy",
      "intervention_abstain","wrong_confident")

def cases(seeds):
    rows=[]
    for seed in seeds:
        rows.extend(evaluate_case(make_case(seed,REDUNDANCY[seed%3])))
    return rows

def select_codecs(rows):
    """Predeclared selection on development graphs only; no family at inference."""
    selected={}
    for budget in BUDGETS:
        means={}
        for p in POLICIES:
            grp=[r for r in rows if r["budget"]==budget and r["policy"]==p]
            means[p]=(float(np.mean([r["intervention_success"] for r in grp])),
                      float(np.mean([r["rule_recall"] for r in grp])),
                      -float(np.mean([r["bytes"] for r in grp])))
        # Primary target intervention; secondary structure recall; tertiary bytes.
        selected[str(budget)]=max(POLICIES,key=lambda p:means[p])
    return selected

def add_selected(rows,selected):
    return rows+[dict(r,policy="selected_codec",codec=r["policy"]) for r in rows
                 if r["policy"]==selected[str(r["budget"])]]

def means(rows):
    out={}
    for key in KEYS:
        values=[r[key] for r in rows if r[key] is not None]
        out[key]=float(np.mean(values)) if values else None
    out["n_graphs"]=len(rows)
    return out

def summarize(rows):
    out={}
    for family in ("all",)+REDUNDANCY:
        out[family]={}
        for budget in BUDGETS:
            grp=[r for r in rows if r["budget"]==budget and (family=="all" or r["family"]==family)]
            out[family][str(budget)]={p:means([r for r in grp if r["policy"]==p])
                                   for p in ("raw_full",)+POLICIES+("selected_codec",)}
    return out

def bootstrap(rows,seed):
    rng=np.random.default_rng(seed);out={}
    for fam in ("all",)+REDUNDANCY:
        for budget in BUDGETS:
            grp=[r for r in rows if r["budget"]==budget and (fam=="all" or r["family"]==fam)]
            for a,b in (("abstract_module","packed_module"),("abstract_module","flattened_abstract"),
                        ("compact_relevant","flattened_compact"),("abstract_blind","packed_blind"),
                        ("compact_relevant","raw_relevant")):
                for metric in ("intervention_success","rule_recall","wrong_confident"):
                    x={r["seed"]:r[metric] for r in grp if r["policy"]==a}
                    y={r["seed"]:r[metric] for r in grp if r["policy"]==b}
                    d=np.array([x[s]-y[s] for s in sorted(x)])
                    ix=rng.integers(0,len(d),size=(1000,len(d)))
                    out[f"{fam}:{budget}:{metric}:{a}-minus-{b}"]={
                        "mean":float(d.mean()),
                        "bootstrap95":np.quantile(d[ix].mean(axis=1),[.025,.975]).tolist()}
    return out

def ambiguity(seed,count):
    rows=[]
    for s in range(seed,seed+count):
        complete=noninjective_pair(s,False);lossy=noninjective_pair(s,True)
        for name,pair in (("complete",complete),("connective_omitted",lossy)):
            collision=pair[0][0]==pair[1][0] and pair[0][1]==pair[1][1]
            conflict=pair[0][2]!=pair[1][2]
            for idx,(obs,q,true,pred) in enumerate(pair):
                rows.append(dict(seed=s,encoding=name,variant=idx,observation_hex=obs.hex(),
                                 query=q,true=true,pred=pred,correct=int(true==pred),
                                 pair_observation_collision=int(collision),pair_target_conflict=int(conflict)))
    return rows

def run(development,test,replication,start_seed,out):
    if min(development,test,replication)<3 or max(development,test,replication)>10000 or start_seed<0:
        raise ValueError("invalid splits")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    split={"development":list(range(start_seed,start_seed+development)),
           "test":list(range(start_seed+10000,start_seed+10000+test)),
           "replication":list(range(start_seed+20000,start_seed+20000+replication))}
    assert len(set(sum(split.values(),[])))==development+test+replication
    dev=cases(split["development"]);selected=select_codecs(dev)
    testrows=add_selected(cases(split["test"]),selected)
    repro=add_selected(cases(split["replication"]),selected)
    amb=ambiguity(start_seed+30000,100)
    report={"design":{"split_seeds":split,"budgets_bytes":list(BUDGETS),"target_modules":24,
                      "total_modules":32,"rules_per_module":3,"queries_per_graph":384,
                      "redundancy_families":list(REDUNDANCY),
                      "budget":"persistent serialized payload only; current chapter, code and common query schema excluded",
                      "selection":"codec chosen on development graphs; frozen for both unseen sets",
                      "primary":"intervention_success",
                      "caveat":"Synthetic canonical logical circuits, observed relevance flags, no human or LLM experiment."},
            "selected_codecs":selected,
            "test":summarize(testrows),"replication":summarize(repro),
            "ambiguity":{name:{"accuracy":float(np.mean([r["correct"] for r in amb if r["encoding"]==name])),
                               "collision_rate":float(np.mean([r["pair_observation_collision"] for r in amb if r["encoding"]==name])),
                               "target_conflict_rate":float(np.mean([r["pair_target_conflict"] for r in amb if r["encoding"]==name]))}
                         for name in ("complete","connective_omitted")},
            "paired_test":bootstrap(testrows,start_seed+19),"paired_replication":bootstrap(repro,start_seed+29)}
    # Make columns shared across selected and nonselected rows.
    for rows in (dev,testrows,repro):
        for row in rows:row.setdefault("codec",row["policy"])
    write_csv(out/"development.csv",dev);write_csv(out/"test.csv",testrows);write_csv(out/"replication.csv",repro)
    write_csv(out/"ambiguity.csv",amb)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development",type=int,default=60)
    p.add_argument("--test",type=int,default=90)
    p.add_argument("--replication",type=int,default=90)
    p.add_argument("--seed",type=int,default=90000)
    p.add_argument("--out",type=Path,default=Path("runs/structural_memory"))
    a=p.parse_args()
    print(json.dumps(run(a.development,a.test,a.replication,a.seed,a.out),indent=2))
if __name__=="__main__":main()
