from predict import *
import csv,hashlib,json
from pathlib import Path
def rules(pred):
    p=pred['mix']
    a=alarm(p,.25)
    def wait(t):return np.where(a<24,np.maximum(t,a),24)
    def after14(c):return alarm(np.where(np.arange(1,24)[None,:]<14,-1,p),c)
    return {'primary':a,'cautious':alarm(p,.1),'strict':alarm(p,.50),
              'gap_only':alarm(pred['gap'],.25),'gate_only':alarm(pred['gate'],.25),
              'fixed14':np.full(len(p),14,int),'fixed13':np.full(len(p),13,int),
              'from14':after14(.25),'from14_cautious':after14(.10)}
def evaluate():
    sha,fn=Path('predictions.sha256').read_text().split()
    assert hashlib.sha256(Path(fn).read_bytes()).hexdigest()==sha
    z=load('audit');p=dict(np.load('scores.npz')); lab=load('audit_labels')
    f=lab['first'];tau=lab['tau'];rev=lab['reversed'];s=lab['screen'];seed=z['seed']
    valid=(tau>0)&(tau<=24)&~rev
    i=np.arange(len(s))
    alg=rules(p)
    assert int(p['fixed'])==14
    def one(a,group):
        flag=a<24
        c=group&valid
        d=tau-a
        # Index 25 is the unchanged path, not a removal at t25.
        at=f[i,np.where(flag,a,25)]
        next_step=f[i,np.where(flag,a+1,25)]
        e=c&flag&(d==1)
        timely=c&flag&(d>0)
        lead=(f[:,-1]-a)[timely]
        assert (at[e]==0).all() and (next_step[e]>0).all()
        assert (at[timely]==0).all()
        assert (at[c&flag&~timely]>0).all()
        return dict(n=int(group.sum()),valid=int(c.sum()),exact=int(e.sum()),two_before=int((c&flag&(d==2)).sum()),
          early=int((c&flag&(d>2)).sum()),late=int((c&flag&(d<=0)).sum()),miss=int((c&~flag).sum()),
          in_time=int(timely.sum()),lead_to_deadline_median=float(np.median(d[timely])) if timely.any() else None,
          lead_to_activation_median=float(np.median(lead)) if timely.any() else None,
          fired_without_intervention=int((group&(f[:,-1]>0)).sum()),warned_all=int((group&flag).sum()),
          no_fire_after_policy=int((group&(at==0)).sum()),prevented_vs_no_action=int((group&(at==0)&(f[:,-1]>0)).sum()),
          ended_up_causing_fire=int((group&(at>0)&(f[:,-1]==0)).sum()),warned_no_deadline=int((group&flag&(tau==25)).sum()))
    res={}
    for name,m in [('all',i>=0),('signals',s),('still_safe14',s&(f[:,14]==0))]:
        res[name]={k:one(a,m) for k,a in alg.items()}
        res[name]['context']=dict(graphs=int(len(set(seed[m]))),valid_graphs=int(len(set(seed[valid&m]))),reversed=int((rev&m).sum()),
           zero=int((m&(tau==0)).sum()),no_boundary=int((m&(tau==25)).sum()),same_as_visible=int((valid&m&(tau==f[:,-1])).sum()),
           previous_boundary=int((m&valid&(tau<f[:,-1])).sum()),too_late_14=int((m&(f[:,14]>0)).sum()),alerted_before14=int((m&(alg['primary']<14)).sum()),
           by14_not_fired_yet=int((m&(f[:,14]>0)&(f[:,-1]>14)).sum()))
        print(name,res[name]['context'])
        for k,v in list(res[name].items())[:-1]:print(k,*[v[l] for l in ('n','valid','exact','two_before','early','late','miss','in_time','lead_to_activation_median','warned_all','no_fire_after_policy','prevented_vs_no_action','ended_up_causing_fire','warned_no_deadline')])
    with open('decisions.csv','w',encoding='utf-8-sig',newline='') as dest:
        w=csv.writer(dest)
        w.writerow(['seed','direction','dose','gates','screen14','valid','nonmonotone','first_fail','no_removal_first_fire','alert','lead','status','fire_when_removed_at_alert','fire_when_removed_next','alert10','alert50','gap_only','gate_only','monitor_from14']+['if_removed_t'+str(j) for j in range(25)])
        for j,a in enumerate(alg['primary']):
            d=int(tau[j]-a)
            status='nonmonotone' if rev[j] else 'spontaneous' if tau[j]==0 else 'no_boundary' if tau[j]==25 else 'miss' if a==24 else 'exact' if d==1 else 'two_before' if d==2 else 'early' if d>2 else 'late'
            w.writerow([seed[j],z['direction'][j],z['dose'][j],z['gates'][j],int(s[j]),int(valid[j]),int(rev[j]),tau[j] if tau[j]<=24 else '',f[j,-1] or '',a if a<24 else '',d if valid[j] and a<24 else '',status,
                        f[j,a] if a<24 else '',f[j,a+1] if a<24 else '',*[alg[k][j] if alg[k][j]<24 else '' for k in ['cautious','strict','gap_only','gate_only','from14']],*f[j,:25]])
    Path('results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':evaluate()
