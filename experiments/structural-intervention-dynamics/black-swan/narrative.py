"""Read raw per-line AI ratings. Recompute the trigger, no interpolation."""
import csv
from pathlib import Path
import numpy as np
from watch import Watch

def read(j):
    p=Path('text')/str(j)
    arms='AB' if j==1 else 'BA' # normal then shock
    a=np.array([np.loadtxt(p/f'ratings_{s}.txt') for s in arms])
    b=np.array([np.loadtxt(p/f'end_{s}.txt') for s in arms])
    assert b.shape==(2,5)
    w=Watch()
    rr=[w.update(x) for x in a.mean(0)]
    assert rr[-1]['fire'] and sum(r['fire'] for r in rr)==1
    return a,b,rr

def export():
    for j in (1,2):
        p=Path('text')/str(j)
        a,b,rr=read(j);t=len(rr)
        sc=(p/'scene.txt').read_text(encoding='utf8').splitlines()
        cont=(p/'follow.txt').read_text(encoding='utf8').splitlines()
        planned=(p/'pre.txt').read_text(encoding='utf8').splitlines()
        choices={s[:2]:s[2:] for s in planned[1:]}
        assert len(sc)==t and len(cont)==4
        with (p/'series.csv').open('w',encoding='utf-8-sig',newline='') as fh:
            wr=csv.writer(fh)
            wr.writerow(['行','通常の文章','介入の文章','通常側の評点','介入側の評点','共通期間の平均評点','20本移動平均','母標準偏差','上限','z','初回シグナル'])
            for i,r in enumerate(rr):
                wr.writerow([i+1,sc[i],sc[i],*a[:,i],r['score'],r['mean'],r['sd'],r['upper'],r['z'],int(r['fire'])])
            for i in range(5):
                wr.writerow([t+i+1,choices['通常'] if i==0 else cont[i-1],choices['介入'] if i==0 else cont[i-1],*b[:,i]]+['']*6)
        print(j,rr[-1],a[:,-1],b)
if __name__=='__main__': export()
