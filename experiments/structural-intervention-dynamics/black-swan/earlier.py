"""Exploratory rerun with the previous ten bars as reference, without including t."""
import numpy as np
import branch
from concurrent.futures import ProcessPoolExecutor

def short_rule(row):
    old=branch.signal
    def swap(x,n=20,k=3.,lag=0):
        if n==20 and k==3.:return old(x,10,3.,1)
        return old(x,n,k,lag)
    try:
        branch.signal=swap
        t,_,_,G,Q,_=branch.run(row)
        return t,Q[[0,2,4,5,6]],G[[0,2,4,5,6]]
    finally:branch.signal=old

if __name__=='__main__':
    z=dict(np.load('test.npz'))
    rows=zip(*(z[k] for k in ('seed','direction','dose','gates','gap','levels')))
    with ProcessPoolExecutor(6) as pool:
        t,Q,G=map(np.array,zip(*pool.map(short_rule,rows,chunksize=12)))
    main=np.load('paths.npz')
    assert np.array_equal(t,main['lag10'])
    assert np.allclose(Q[:,1],main['Q'][:,9],rtol=0,atol=1e-12)
    np.savez_compressed('early.npz',t=t,Q=Q,G=G,arms=['keep','shock','release','shock_off','triple_off'])
