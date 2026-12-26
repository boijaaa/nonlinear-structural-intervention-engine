"""One-shot signed interventions on a constant stimulus. t means after observing t, before t+1."""
import numpy as np
from nlsie.nonlinear import make_case
from concurrent.futures import ProcessPoolExecutor
import sys

ARMS=['keep','pause','shock','triple','release','shock_off','triple_off','delay','bb2','lag10','zero']
T=96

def signal(x,n=20,k=3.,lag=0):
    # t0 is initialization. No padding or future information.
    for t in range(n+lag, min(25,len(x))):
        w=x[t-n-lag+1:t-lag+1]
        sd=w.std()
        if sd>1e-12 and x[t]>=w.mean()+k*sd:
            return t
    return 0

def schedules(t,b,l):
    # u[t] is the extra input in units of A applied from state t to t+1.
    u=np.ones((len(ARMS),T))
    u[-1]=0
    if t:
        u[1:4,t]=[0,-1,-3]
        u[4:7,t:]=0
        u[5:7,t]=[-1,-3]
        u[7,t+1]=-1
    if b:u[8,b]=-1
    if l:u[9,l]=-1
    return u

def run(row):
    seed,dr,dose,targets,gap,lv=row
    t=signal(gap); b=signal(gap,k=2.);l=signal(gap,n=10,lag=1)
    p,x=make_case(int(seed))
    ids=[int(j[1:]) for j in dr.split('+')]
    tg=[4+int(j[1:]) for j in targets.split(',')]
    a=np.zeros(4);a[ids]=dose/len(ids)
    u=schedules(t,b,l)
    inp=x[:4]+u[:,:,None]*a
    clipped=((inp>1)|(inp<0)).any((1,2))
    np.clip(inp,0,1,out=inp)
    na=len(u)
    # Initialize both models before the input.
    nl=np.tile(x,(na,1))
    prev=nl[:,:4].copy()
    g=nl[:,4:8].copy(); f=nl[:,8:].copy(); dg=np.zeros_like(g)
    G=np.zeros((na,T+1));Q=np.zeros_like(G)
    Q[:,0]=np.sort(nl[:,tg],axis=-1)[:,-2]
    levels=np.empty((25,4));levels[0]=nl[0,4:8]
    for it in range(T):
        curr=inp[:,it]
        nl[:,:4]=curr
        nl=p.step(nl)
        # Extend the previous SIE incremental edge propagation through changes of driver.
        ng=np.clip(g+.8*((curr-prev)@p.w.T+dg*p.self_gain),0,1)
        nf=np.clip(f+.8*dg[:,p.followers]*p.follower_gain,0,1)
        dg=ng-g
        stop=(np.max(abs(dg),axis=1)<1e-9)&(np.max(abs(nf-f),axis=1)<1e-9)
        dg[stop]=0.
        prev,g,f=curr,ng,nf
        sr=np.concatenate((g,f),axis=1)-x[4:]
        nr=nl[:,4:]-nl[-1:,4:]
        G[:,it+1]=abs(sr-nr).mean(1)
        Q[:,it+1]=np.sort(nl[:,tg],axis=-1)[:,-2]
        if it<24:levels[it+1]=nl[0,4:8]
    assert abs(levels-lv).max()<1e-10
    assert abs(G[0,:25]-gap).max()<1e-10
    assert (signal(G[0]),signal(G[0],k=2.),signal(G[0],n=10,lag=1))==(t,b,l)
    for i,when in enumerate([0]+[t]*6+[t+1 if t else 0,b,l]):
        end=when+1 if when else T+1
        assert abs(G[i,:end]-G[0,:end]).max()<1e-12
        assert abs(Q[i,:end]-Q[0,:end]).max()<1e-12
    return t,b,l,G,Q,clipped

def main(source='test.npz',out='paths.npz'):
    d=dict(np.load(source))
    rows=zip(*(d[k] for k in ('seed','direction','dose','gates','gap','levels')))
    with ProcessPoolExecutor(6) as pool:
        r=list(pool.map(run,rows,chunksize=12))
    res={k:np.array(a) for k,a in zip(['touch','bb2','lag10','G','Q','clipped'],zip(*r))}
    np.savez_compressed(out,**res,arms=ARMS)
    print(len(r),np.bincount(res['touch']),np.sum(res['clipped'],axis=0))
if __name__=='__main__': main(*sys.argv[1:])
