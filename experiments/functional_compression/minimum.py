"""Single module, deterministic code chosen before x and target are known.
The decoder receives the input and target; no wiring side information.
"""
from codec import FWD, p, c
from check import action
T=list(FWD)
assert len(T)==68
# target is always 1-current output. No constraint on impossible queries.
choices={y:[action(y,i) if y[i]!=t else frozenset(range(-1,4))
            for i,t in p(range(16),range(2))] for y in T}
def compatible(a,b):
    return all(x&y for x,y in zip(choices[a],choices[b]))
edges=[(a,b) for a,b in c(T,2) if compatible(a,b)]
involved=set().union(*edges)
alone=set(T)-involved
assert len(alone)==62 and len(edges)==6
assert all(sum(v in e for e in edges)==2 for v in involved)
assert not any(compatible(a,b) and compatible(b,d) and compatible(d,a)
               for a,b,d in c(involved,3))
matching=next(m for m in c(edges,3) if set().union(*m)==involved)
groups=[(a,) for a in alone]+list(matching)
for group in groups:
    for k in range(32):
        allowed=frozenset.intersection(*(choices[y][k] for y in group))
        assert allowed
print('truth tables',len(T),'compatible pairs',len(edges),'isolated',len(alone))
print('minimum intervention-only symbols',len(alone)+len(involved)//2)
print('achieved with',len(groups),'symbols')
