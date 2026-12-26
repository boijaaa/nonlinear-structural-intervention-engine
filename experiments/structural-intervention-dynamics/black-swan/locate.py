"""Identify concentrations of response thresholds. All quantities are synthetic."""
import numpy as np
from nlsie.nonlinear import make_case,actions,rollout,energy,Action
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=actions()
grid=np.arange(1,21)/200
def pulses(levels,directions=D):
    return [Action(a.name,{k:v*10*float(r) for k,v in a.deltas.items()}) for a in directions for r in levels]
def first(path):
    high=(path[1:,-5:,4:8]>.7).all(1).reshape(10,-1,4)
    valid=(path[0,0,4:8]<.30)&(path[0,-5:,4:8]<.30).all(0)
    return (high & (high.cumsum(1)==1) & valid)
def predict(obs):
    # Only t=0,1,2 for zero and the two probe sizes. No graph weights as inputs.
    g=obs[:,:,4:8]
    target=(g[:,1:]-.55*g[:,:-1])/.45
    logodds=np.log(np.clip(target,1e-14,1-1e-14)/np.clip(1-target,1e-14,1))/22.
    fields=logodds-.45*(energy(obs[:,:-1])-energy(obs[0,0]))[:,:,None]
    delta=g[:,1]-g[:,0]
    denom=(delta**2).sum(0)
    gain=(delta*(fields[:,1]-fields[:,0])).sum(0)/np.maximum(denom,1e-20)
    f0=fields[0,0]
    a,b=(fields[1:,0]-f0).reshape(10,2,4).transpose(1,0,2)
    z=grid[None,:,None]/.01
    f=f0+z*a[:,None,:]+(z*(z-1)/2)*(b-2*a)[:,None,:]
    initial=g[0,0]
    y=np.broadcast_to(initial,f.shape).copy()
    high=True;low=True
    base=initial.copy()
    for step in range(24):
        y=.55*y+.45/(1+np.exp(-22*(f+gain*(y-initial))))
        base=.55*base+.45/(1+np.exp(-22*(f0+gain*(base-initial))))
        if step>=19:
            high=high&(y>.7)
            low=low&(base<.3)
    return high & (high.cumsum(1)==1) & low & (initial<.3)
def mask(v):
    return ','.join('g'+str(i) for i in np.flatnonzero(v))
def trial(seed):
    p,x=make_case(seed)
    pred=predict(rollout(p,x,pulses([.01,.02]),2))
    actual=first(rollout(p,x,pulses(grid),24,mode='no_energy'))
    full=first(rollout(p,x,pulses(grid),24))
    j0=4
    rows=[]
    for d,j in zip(*np.where((pred.sum(2)>=2)|(actual.sum(2)>=2)|(full.sum(2)>=2))):
        if j<j0:continue
        rows.append((seed,D[d].name.split(':')[0],grid[j-1],grid[j],mask(pred[d,j]),mask(actual[d,j]),mask(full[d,j])))
    return rows,int((pred[:,j0:]!=actual[:,j0:]).sum())
def report(start,n,filename):
    with ProcessPoolExecutor(5) as pool:
        output=list(pool.map(trial,range(start,start+n),chunksize=10))
    rows=[r for group,_ in output for r in group]
    with open(filename,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['seed','direction','above','through','predicted_isolated','verified_isolated','full']);w.writerows(rows)
    print(filename,'mismatched gate bins',sum(x for r,x in output))
    for i in (4,5,6):
        subset=[r for r in rows if ',' in r[i]]
        print(i,len(subset),'cases',len({r[0] for r in subset}),subset[:3])
    print('shared', [r for r in rows if len(set(r[4].split(','))&set(r[6].split(',')))>=2][:10])
if __name__=='__main__':
    report(10000,100,'original.csv')
    report(1510000,1000,'fresh.csv')
