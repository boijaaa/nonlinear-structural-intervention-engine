"""Run: python experiments/functional_compression/codec.py --out runs/functional_compression
Python 3.10+, NumPy. No training. Reads trusted local source only.
"""
from check import sm, p, c
import argparse, csv
import numpy as np
from pathlib import Path
from collections import defaultdict
from statistics import mean
PAIRS=[list(c(range(i),2)) for i in (4,5,6)]
def to_id(rs):
    a,b,d=sorted(rs,key=lambda r:r.gate)
    if (d.left,d.right)!=(4,5): raise ValueError("outside v0.5 motif grammar")
    return 8*(10*PAIRS[0].index((a.left,a.right))+PAIRS[1].index((b.left,b.right)))+4*a.op+2*b.op+d.op

def from_id(m,j):
    if not 0<=j<480: raise ValueError("bad motif")
    return tuple(sm.Rule(m,i,*ab,(j>>(2-i))&1) for i,ab in enumerate((PAIRS[0][j//80],PAIRS[1][j//8%10],(4,5))))

def function(rs):
    return tuple(map(int,sm.infer({r.gate:r for r in rs})))
# Constant decoder generated from public grammar alone. No per-case training.
def codebooks():
    ids={}
    for j in range(480):
        rs=from_id(0,j)
        assert to_id(rs)==j
        ids.setdefault(function(rs),j)
    assert len(ids)==68
    return {y:i for i,y in enumerate(ids)},tuple(ids.values())
FWD,REV=codebooks()

def update(blob,chapter,width):
    rs=tuple(map(sm.unraw,chapter))
    m=rs[0].module
    assert all(r.module==m for r in rs)
    code=to_id(rs) if width==9 else FWD[function(rs)]
    state=int.from_bytes(blob,'little')
    offset=width*m
    assert state>>offset & ((1<<width)-1)==0
    return (state|((code+1)<<offset)).to_bytes(4*width,'little')

def encode(chapters,width):
    blob=bytes(4*width)
    for chapter in chapters:
        # No knowledge of seed, target flag, family, future queries or previous chapters beyond blob.
        blob=update(blob,chapter,width)
    return blob

def decode(blob,width):
    out=[]
    for m in range(32):
        j=((int.from_bytes(blob,'little')>>(m*width)) & ((1<<width)-1))-1
        if j<0: raise ValueError("missing module")
        out.extend(from_id(m,j if width==9 else REV[j]))
    return out

def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for split,start,count in [('development',90000,60),('test',100000,90),('replication',110000,90),('extra',410000,300)]:
        for seed in range(start,start+count):
            family=sm.REDUNDANCY[seed%3]
            case=sm.make_case(seed,family)
            truth=sm.true_outputs(case)
            for name in ['abstract_module','abstract_blind','flattened_abstract','index9','function7']:
                if name.startswith(('index','function')):
                    w=int(name[-1])
                    blob=encode(case.chapters,w)
                    rs=decode(blob,w)
                    if w==9: assert len(rs)==96 and all(case.truth[r.module][r.gate]==r for r in rs)
                    else: assert all(function(rs[3*m:3*m+3])==function(case.truth[m].values()) for m in range(32))
                else:blob,rs=sm.encode(case,48,name)
                v=sm.metrics(case,blob,rs,truth)
                if name in ('index9','function7'):
                    assert v['output_accuracy']==v['intervention_success']==1.0
                rows.append(dict(split=split,seed=seed,family=family,policy=name,**v))
    with (out/'replay.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    rng=np.random.default_rng(20261226)
    for split in dict.fromkeys(r['split'] for r in rows):
        values=defaultdict(list)
        for r in rows:
            if r['split']==split: values[r['policy']].append(r)
        for k,vs in values.items():
            print(split,k,len(vs),{key:round(mean(v[key] for v in vs),6) for key in ('bytes','rule_recall','intervention_success','wrong_confident')})
        d=np.array([1-v['intervention_success'] for v in values['abstract_module']])
        print('index9 - abstract_module, mean & paired percentile 95%:',d.mean(),np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975]))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/functional_compression"))
    run(parser.parse_args().out)

