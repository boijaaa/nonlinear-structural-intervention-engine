from prepare import *
from inspect_cross import series
import sys
def run_case(seed):
    p,x=make_case(seed)
    pred=predict(rollout(p,x,pulses([.01,.02]),2))
    out=[]
    for d,j in zip(*np.where(pred.sum(2)>=2)):
        if j<5: continue
        group=np.where(pred[d,j])[0]
        lower=grid[j-1]
        act=pulses([lower],[D[d]])
        s=direct(p,x,act)
        path=rollout(p,x,pulses(grid[:j],[D[d]]),24)
        gap=np.abs(s[0]-(path[-1,:,4:]-path[0,:,4:])).mean(-1)
        high=(path[1:,-5:,4:8]>.7).all(1)
        eligible=(x[4:8]<.3)&(path[0,-5:,4:8]<.30).all(0)
        target=(high[-1] & ~high[:-1].any(0) & eligible)
        hit=int(target[group].sum()>=2)
        gates=path[-1,:,4:8]
        v=(gates[:,group]>.7).sum(1)>=2
        jt=int(np.argmax(v)) if v.any() else 0
        out.append((seed,D[d].name.split(':')[0],lower,mask(pred[d,j]),gap,jt,hit,gates))
    return out
if __name__=='__main__':
    start,n,out=sys.argv[1:]
    with ProcessPoolExecutor(6) as pool:
        rows=[v for vv in pool.map(run_case,range(int(start),int(start)+int(n)),chunksize=16) for v in vv]
    np.savez_compressed(out,**{k:np.array(x) for k,x in zip(('seed','direction','dose','gates','gap','jt','hit','levels'),zip(*rows))})
    print(out,len(rows))
