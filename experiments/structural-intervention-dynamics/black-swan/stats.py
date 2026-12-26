"""Recompute the paired summaries from the result files. Python 3.10+ and NumPy."""
from pathlib import Path
import numpy as np, json,csv
from branch import signal
def summarize():
    z=dict(np.load('test.npz'))
    m=dict(np.load('paths.npz')); e=dict(np.load('early.npz'))
    n=len(z['seed']); i=np.arange(n); t=m['touch']
    ok=t>0; hit=z['hit']==1
    q=m['Q'][i,0,t]; active=q>.7
    assert np.all(t==[signal(x) for x in z['gap']])
    assert np.allclose(z['gap'],m['G'][:,0,:25],rtol=0,atol=1e-10)
    assert np.array_equal(e['t'],m['lag10'])
    assert np.allclose(e['Q'][:,1],m['Q'][:,9],rtol=0,atol=1e-12)
    assert np.allclose(e['G'][:,1],m['G'][:,9],rtol=0,atol=1e-12)
    assert np.all((~ok)|(m['bb2']>0))
    rows=[]; detail=[]
    def analyze(name,data,arms,u,sel):
        qs,gs=data['Q'],data['G']
        q0=qs[i,0,u]; g0=gs[i,0,u]
        for a in arms:
            r=dict(group=name,arm=data['arms'][a],n=sel.sum(),graphs=len(set(z['seed'][sel])),
                   median_step=np.median(u[sel]),on_touch=((q0>.7)&sel).sum())
            for k in (1,5,20):
                for tag,arr,x0 in [('Q',qs,q0),('G',gs,g0)]:
                    x=arr[i,a,u+k]
                    r[f'{tag}_falls_{k}']=np.sum(sel&(x<x0-1e-9))
                    r[f'{tag}_below_keep_{k}']=np.sum(sel&(x<arr[i,0,u+k]-1e-9))
                r[f'off_{k}']=np.sum(sel&(qs[i,a,u+k]<=.70))
            r['off_92_96']=np.sum(sel&(qs[:,a,-5:]<=.70).all(1))
            r['on_92_96']=np.sum(sel&(qs[:,a,-5:]>.70).all(1))
            r['never_on']=np.sum(sel&(qs[:,a,:]<=.70).all(1))
            rows.append(r)
    for name,sel in [('primary',ok),('cross_only',t>20),('first_window',t==20),('active',ok&active),
                     ('inactive',ok&~active),('pool_hit',ok&hit),('pool_miss',ok&~hit)]:
        analyze(name,m,range(8),t,sel)
    analyze('2sigma',m,[0,8],m['bb2'],m['bb2']>0)
    analyze('2sigma_in_primary',m,[0,8],m['bb2'],ok)
    analyze('lag10',e,range(5),e['t'],e['t']>0)
    analyze('lag10_pool',e,range(5),e['t'],(e['t']>0)&hit)
    analyze('lag10_common',e,range(5),e['t'],(e['t']>0)&ok)
    for j in i:
        r={k:z[k][j] for k in ('seed','direction','dose','gates','hit','jt')}
        r.update(t20_3=t[j],t20_2=m['bb2'][j],t10_lag=e['t'][j])
        for arr,tm,arms,tag in [(m,t,range(8),'main'),(e,e['t'],range(5),'lag')]:
            for key in ('Q','G'):
                r[f'{tag}_{key}_start']=arr[key][j,0,tm[j]] if tm[j] else ''
                for a in arms:
                    for k in (1,5,20):
                        r[f"{tag}_{key}_{arr['arms'][a]}_{k}"]=arr[key][j,a,tm[j]+k] if tm[j] else ''
        detail.append(r)
    for p,lines in [('results.csv',rows),('cases.csv',detail)]:
        with open(p,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=lines[0]);w.writeheader();w.writerows(lines)
    stats=dict(n=n,graphs=len(set(z['seed'])),signals=int(ok.sum()),hits=int(hit.sum()),
               touch_counts=np.bincount(t).tolist(),clipped=m['clipped'].sum(0).tolist())
    Path('counts.json').write_text(json.dumps(stats,indent=2)+'\n')
    for r in rows:
        if r['group'] in ['primary','lag10','lag10_pool','lag10_common','2sigma_in_primary']:
            print(*[r[k] for k in ('group','arm','n','median_step','on_touch','Q_falls_1','Q_falls_5','G_falls_5','off_92_96','never_on')])
if __name__=='__main__': summarize()
