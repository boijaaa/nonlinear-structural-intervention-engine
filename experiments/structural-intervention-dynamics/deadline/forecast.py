from predict import *
import csv,hashlib,sys
from pathlib import Path
def forecast():
    for line in Path('fixed.sha256').read_text().splitlines():
        h,path=line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    dev=inputs(load('fresh','new'))
    yy=load('fresh_labels','new_labels')
    zz=inputs(load('audit'))
    allpred={}
    for mode in ['mix','gap','gate']:
        mdl=train(dev,yy,mode)
        pred=score(mdl,zz,mode)
        # Validate in streaming form: future entries are literally absent.
        for t in range(1,24):
            current={k:(v[:,:t+1] if k in ('gap','levels') else v) for k,v in zz.items()}
            assert np.array_equal(pred[:,t-1],score(mdl,current,mode)[:,-1])
        allpred[mode]=pred
    mask=(yy['tau']>0)&(yy['tau']<25)&(~yy['reversed'])
    fixed=np.bincount(yy['tau'][mask]-1).argmax()
    print('best fixed',fixed,'streaming checks OK',flush=True)
    np.savez_compressed('scores.npz',**allpred,fixed=fixed)
    with open('predicted.csv','w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file);w.writerow(['row','alert25','alert10','alert50','only_gap','only_gates']+['score_t'+str(j) for j in range(1,24)])
        alerts=[alarm(allpred[m],v) for m,v in [('mix',.25),('mix',.10),('mix',.5),('gap',.25),('gate',.25)]]
        for j,p in enumerate(allpred['mix']):w.writerow([j,*[int(a[j]) if a[j]<24 else '' for a in alerts],*p])
if __name__=='__main__':forecast()
