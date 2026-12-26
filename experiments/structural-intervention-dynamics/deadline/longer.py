"""Validation labels only. Simulate removal at each time 0..24 on separate copies of an input path."""
from nlsie.nonlinear import make_case
from concurrent.futures import ProcessPoolExecutor
from signals import signals
import numpy as np,sys
from pathlib import Path
def one(item):
    seed,direction,dose,gates,expected=item
    p,baseline=make_case(int(seed))
    drivers=[int(q[1:]) for q in direction.split('+')]
    group=[4+int(q[1:]) for q in gates.split(',')]
    x=np.tile(baseline,(26,1));x[:,drivers]+=dose/len(drivers)
    first=np.zeros(26,dtype=np.int16)
    lv=np.zeros((25,4))
    for t in range(193):
        if t<=24:
            lv[t]=x[-1,4:8]
            x[t,:4]=baseline[:4]
        above=(x[:,group]>.70).sum(1)>=2
        first[above&(first==0)]=t
        if t<192:x=p.step(x)
    assert np.allclose(lv,expected,rtol=0,atol=1e-10)
    # The unforced system may drift past threshold on its own by t=192. Keep tau=0.
    assert np.all(first[:-1][(np.arange(25)>=first[-1])&(first[-1]>0)]==first[-1])
    return first
def make(prefix):
    z=dict(np.load(prefix+'.npz',allow_pickle=False))
    args=zip(*[z[k] for k in ['seed','direction','dose','gates','levels']])
    with ProcessPoolExecutor(6) as pool:
        first=np.stack(list(pool.map(one,args,chunksize=8)))
    v=signals(z['gap'][:,:15])
    screen=v['mtf']&(v['rebound']>0)&((z['jt']==0)|(z['jt']>14))
    hist=first[:,:25]>0
    tau=np.where(hist.any(1),hist.argmax(1),25)
    reversed_=np.any(hist[:,:-1]&~hist[:,1:],axis=1)
    np.savez_compressed(prefix+'_long.npz',first=first,tau=tau,screen=screen,reversed=reversed_)
    print(prefix, len(tau),'nonmonotone', reversed_.sum(), 'deadlines',np.bincount(tau),'screen',screen.sum(),np.bincount(tau[screen]),flush=True)
if __name__=='__main__':
    for file in sys.argv[1:]:make(file)
