import numpy as np
from prepare import get_rows
def series(z,k,tol=1e-9,fast=2,slow=5):
 y=z[:,k::k]
 diff=np.stack([y[:,j-fast:j].mean(1)-y[:,j-slow:j].mean(1) for j in range(slow,y.shape[1]+1)],axis=1)
 sign=(diff>tol).astype(int)-(diff< -tol).astype(int)
 out=np.zeros_like(z,dtype=int)
 out[:,(slow+1)*k::k]=np.where(sign[:,:-1]*sign[:,1:]==-1,sign[:,1:],0)
 return out
def report(z):
 gap=z['gap']
 c=z['count']>=2
 onset=np.where(c.any(1),c.argmax(1),99)
 ev=[]
 for k in [1,2,4]:
  a=series(gap,k)
  ev.append(a)
  for side in [1,-1]:
   i,a_t=np.where(a==side)
   if len(i): print(k,'gc' if side==1 else 'dc',len(i),len(set(i)), 'before/same/after/never',((onset[i]>a_t)&(onset[i]!=99)).sum(),(onset[i]==a_t).sum(),(onset[i]<a_t).sum(),(onset[i]==99).sum(), 't',dict(zip(*[v.tolist() for v in np.unique(a_t,return_counts=True)])))
 a,b,f=ev
 sel=(a==-1).any(1)&(a==1).any(1)&(b==1).any(1)
 print('GC both',((a==1).any(1)&(b==1).any(1)).sum(),'both and DC',sel.sum())
 for i in np.flatnonzero(sel)[:8]:print(i,'gate',onset[i],'dc',np.where(a[i]==-1)[0],'gc',np.where(a[i]==1)[0],'2g',np.where(b[i]==1)[0], 'end',gap[i,-1])
 print('DC -> GC',(np.maximum.accumulate(a==-1,axis=1)&(a==1)).any(1).sum(), 'gc->dc',(np.maximum.accumulate(a==1,axis=1)&(a==-1)).any(1).sum())
if __name__=='__main__':
 for tag in ['base','bands']:
  z=dict(np.load(tag+'.npz'))
  report(z)
  if tag=='bands':
   for j in [0,1]:report({k:v[j::2] for k,v in z.items()})
