"""Check timing, paired trajectories, original trigger formulas, no manipulation of outputs."""
import numpy as np
import csv,hashlib
from pathlib import Path
from watch import Watch
from branch import run
from narrative import read

def main():
    z=dict(np.load('test.npz'));m=dict(np.load('paths.npz'));e=dict(np.load('early.npz'))
    t=m['touch'];ok=t>0;ii=np.arange(len(t)); n=len(t)
    assert len(t)==2640 and ok.sum()==1374
    for item in Path('design.sha256').read_text().splitlines():
        h,name=item.split()
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:
            print('Original file bytes differ (check line endings / regenerated data):',name)
    for j,x in enumerate(z['gap']):
        for m0,n0,k0,lag in [(t[j],20,3,False),(m['bb2'][j],20,2,False),(e['t'][j],10,3,True)]:
            w=Watch(n0,k0,lag)
            signs=[i for i,u in enumerate(x[1:],1) if w.update(u)['fire']]
            assert signs==([int(m0)] if m0 else [])
    for k in [0,1,2,3,4,5,6]:
        for name in ('Q','G'):
            a=m[name]
            assert np.all(np.isfinite(a)) and np.all(a>=0) and np.all(a<=1)
            b=np.where(ok,t,96)
            pre=np.arange(97)[None,:]<=b[:,None]
            assert np.max(abs(a[:,k]-a[:,0])[pre])<1e-12
        if k>=4:
            assert np.allclose(m['Q'][ii,k,t+1],m['Q'][ii,k-3,t+1],rtol=0,atol=1e-12)
    for j in [0,n-1,*[int(np.where(t==a)[0][0]) for a in range(20,25)]]:
        out=run([z[k][j] for k in ('seed','direction','dose','gates','gap','levels')])
        assert np.allclose(m['Q'][j],out[4],rtol=0,atol=1e-10)
        assert np.allclose(m['G'][j],out[3],rtol=0,atol=1e-10)
    for j in (1,2):
        a,b,rr=read(j)
        w=a.mean(0)[-20:]
        assert abs(w.mean()+3*w.std()-rr[-1]['upper'])<1e-10 and rr[-1]['fire']
        assert int(np.count_nonzero([r['fire'] for r in rr]))==1
        f=list(csv.DictReader(open(f'text/{j}/series.csv',encoding='utf-8-sig')))
        assert len(f)==len(rr)+5
        for k,l in enumerate(['通常側の評点','介入側の評点']):
            assert np.array_equal(np.array([float(row[l]) for row in f]),np.r_[a[k],b[k]])
    assert np.array_equal(m['lag10'],e['t'])
    assert np.all((e['t'][ok]>0)&(e['t'][ok]<=t[ok]))
    for data,arm,sel,expected in [(m,2,ok,[149,0,0]),(e,1,ok,[1170,466,0]),(e,3,ok,[1170,937,719])]:
        times=t if data is m else e['t']
        x=data['Q']
        assert [int(np.sum(sel&(x[ii,arm,times+k]<x[ii,0,times]-1e-9))) for k in (1,5,20)]==expected
    print('OK: 2 text examples, 2640 synthetic candidates, 3 timing rules, paired replay.')
if __name__=='__main__':main()
