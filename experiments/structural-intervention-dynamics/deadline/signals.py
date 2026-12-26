import numpy as np
from inspect_cross import series
def first(v):return np.where(v.any(1),v.argmax(1),0)
def bb(x,n=10,k=1.9):
    """t=0 is the initial state, excluded. Rolling window includes current close."""
    y=np.lib.stride_tricks.sliding_window_view(x[:,1:],n,axis=1)
    mid=np.full(x.shape,np.nan)
    sd=mid.copy()
    mid[:,n:]=y.mean(-1)
    sd[:,n:]=y.std(-1,ddof=0)
    ub,lb=mid+k*sd,mid-k*sd
    width=np.divide(ub-lb,mid,out=np.full_like(mid,np.nan),where=mid>1e-12)
    up=np.zeros(x.shape,bool); dn=up.copy();sq=up.copy();after=up.copy();inc=up.copy()
    up[:,1:]=(x[:,:-1]<=ub[:,:-1])&(x[:,1:]>ub[:,1:])
    dn[:,1:]=(x[:,:-1]>=lb[:,:-1])&(x[:,1:]<lb[:,1:])
    sq[:,2:]=(width[:,2:]<width[:,:-2])&(width[:,2:]<width[:,1:-1])
    for d in (1,2):
        after[:,d:]|=sq[:,:-d]&(width[:,d:]>width[:,:-d])
    inc[:,1:]=width[:,1:]>width[:,:-1]
    return dict(mid=mid,ub=ub,lb=lb,width=width,sq=sq,up=up,dn=dn,after=after,inc=inc)
def signals(x):
    a,b=series(x,1),series(x,2)
    dc,gc,mg=first(a==-1),first(a==1),first(b==1)
    z=bb(x)
    return dict(dc=dc,gc=gc,mg=mg,mtf=(0<dc)&(dc<gc)&(gc<=mg),
      squeeze=first(z['sq']),up=first(z['up']),down=first(z['dn']),
      rebound=first(z['up']&z['after']&z['inc']),lower_break=first(z['dn']&z['after']&z['inc']))
