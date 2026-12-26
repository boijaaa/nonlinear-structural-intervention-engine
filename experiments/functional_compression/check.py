"""Exhaustively check the v0.5 motif grammar and connective-loss bounds."""
import collections
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nlsie import structural_memory as sm

c=itertools.combinations
p=itertools.product
def action(y,i):
    return frozenset(j for j in range(4) if y[i^(1<<j)]!=y[i]) or frozenset([-1])
def audit():
    records=[]
    example=None
    for first,second in p(c(range(4),2),c(range(5),2)):
        for ops in p((0,1),repeat=3):
            rs=tuple(sm.Rule(0,g,*ab,ops[g]) for g,ab in enumerate((first,second,(4,5))))
            assert sm.expand(0,sm.signature(rs))==rs
            y=tuple(map(int,sm.infer(dict(enumerate(rs)))))
            flat=tuple(map(int,sm.infer({r.gate:sm.flatten(r) for r in rs})))
            for i in range(16):
                bits=list(map(int,sm.ASSIGNMENTS[i]))
                for r in rs:
                    bits.append((max if r.op else min)(bits[r.left],bits[r.right]))
                assert bits[-1]==y[i]
                target=1-y[i]
                a=action(y,i)
                greedy=next((j for j in range(4) if flat[i^(1<<j)]==target),-1)
                records.append((first,second,ops,i,target,a,greedy,y))
    result={}
    for n in range(4):
        for keep in c(range(3),n):
            groups=collections.defaultdict(list)
            for f,s,o,i,t,a,g,y in records:
                groups[f,s,tuple(o[k] for k in keep),i,t].append((a,o))
            ambiguous=impossible=mass=ceiling=0
            for key,values in groups.items():
                freq=collections.Counter(j for a,o in values for j in a)
                best=max(freq.values())
                ceiling+=best
                ambiguous+=len({a for a,o in values})>1
                if best<len(values):
                    impossible+=1
                    mass+=len(values)
                if not keep and not example:
                    for (a,o),(b,u) in c(values,2):
                        if a.isdisjoint(b) and -1 not in a|b and len(a)==len(b)==1 and len(set(key[0]+key[1]))==4 and 4 not in key[1]:
                            example=str((key, (o,sorted(a)),(u,sorted(b))))
                            break
            result[''.join(map(str,keep)) or '-']=dict(groups=len(groups),multiple_sets=ambiguous,no_common=impossible,rows_no_common=mass,best_correct=ceiling)
    return dict(rows=len(records),functions=len({r[-1] for r in records}),flat_greedy=sum(r[6] in r[5] for r in records),example=example,masks=result)
if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
