"""Models have no access to the graph coefficients, seed, future observations or removal simulations at inference time."""
import os
for k,v in [('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','3'),('MKL_NUM_THREADS','1')]:os.environ[k]=v
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
def load(*prefixes):
    a=[dict(np.load(p+'.npz',allow_pickle=False)) for p in prefixes]
    return {k:np.concatenate([d[k] for d in a]) for k in a[0]}
def inputs(z):
    return {k:z[k] for k in ('gap','levels','gates','dose')}
def lag(x,i):
    return np.concatenate([np.repeat(x[:,:1],i,axis=1),x[:, :-i]],axis=1)[:,:x.shape[1]]
def features(z,mode):
    g=z['gap']; lv=z['levels'];m=len(g)
    tm=np.broadcast_to(np.arange(g.shape[1]),g.shape)
    xx=[tm]
    if mode in ('mix','gap'):
        a=g-lag(g,1)
        xx.extend([g,a,a-lag(a,1),g-lag(g,3),a/(g+1e-8),np.maximum.accumulate(g,axis=1),lag(g,2),lag(g,4)])
    if mode in ('mix','gate'):
        active=np.array([[('g'+str(i)) in j.split(',') for i in range(4)] for j in z['gates']])
        order=np.argsort(-(lv+2*active[:,None,:]),axis=2)
        def reorder(x):return np.take_along_axis(x,order,axis=2)
        rank=reorder(lv)
        diff=lv-lag(lv,1)
        ref=np.broadcast_to(lv[:,:1,:],lv.shape)
        xx.extend([np.broadcast_to(z['dose'][:,None],g.shape),lv.mean(2),lv.std(2),diff.mean(2),lv.max(2),lv.min(2)])
        for matrix in [rank,reorder(diff),reorder(ref),reorder(diff-lag(diff,1)),reorder(diff/(lv+1e-7))]:
            xx.extend(matrix.transpose(2,0,1))
        xx.extend([rank[:,:,0]-rank[:,:,1],np.sum(lv**2,axis=2),np.sum(lv**3,axis=2)])
    return np.stack(xx,axis=-1)[:,1:24]
def train(z,labels,mode):
    f=features(z,mode)
    y=labels['first'][:,2:25]>0
    assert f.shape[:2]==y.shape
    model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=17,learning_rate=.085,min_samples_leaf=32,l2_regularization=1.,random_state=413,early_stopping=False)
    return model.fit(f.reshape(-1,f.shape[-1]),y.ravel())
def score(model,z,mode):
    x=features(z,mode)
    return model.predict_proba(x.reshape(-1,x.shape[-1]))[:,1].reshape(x.shape[:2])
def alarm(p,cut=.5):
    yes=p>=cut
    return np.where(yes.any(1),yes.argmax(1)+1,24)
def stats(lab,a,group):
    tau=lab['tau']
    use=group & (tau>0) & (tau<25)
    diff=tau-a
    return [int(use.sum()),int(((diff==1)&use).sum()),int(((diff==2)&use).sum()),int(((diff>2)&use).sum()),int(((diff<=0)&use).sum()),int(((a==24)&use).sum()),int(((a<24)&group&(tau==25)).sum())]
if __name__=='__main__':
    tr=inputs(load('fresh')); yy=load('fresh_labels')
    va=inputs(load('new')); vv=load('new_labels')
    for mode in ('gate','gap','mix'):
        model=train(tr,yy,mode)
        pp=score(model,va,mode)
        for cut in [.1,.25,.35,.5,.65,.75]:
            a=alarm(pp,cut)
            print(mode,cut,stats(vv,a,vv['tau']>=0),stats(vv,a,vv['screen']),flush=True)
