from predict import *
from assess import rules
from example import replay
import csv,json
from pathlib import Path
def main():
    r=list(csv.DictReader(open('decisions.csv',encoding='utf-8-sig')))
    prior=list(csv.DictReader(open('predicted.csv',encoding='utf-8-sig')))
    assert len(r)==len(prior)==2768
    for a,p in zip(r,prior):
        assert a['alert']==p['alert25']
        hits=[int(a['if_removed_t'+str(j)]) for j in range(25)]
        if int(a['valid']):
            crit=int(a['first_fail'])
            assert all(v==0 for v in hits[:crit]) and all(v>0 for v in hits[crit:])
            if a['status']=='exact':
                assert int(a['alert'])==crit-1 and hits[crit-1]==0 and hits[crit]>0
    for j in np.linspace(0,len(r)-1,15,dtype=int):
        a=r[j]
        for k in {0,14,24,min(24,int(a['first_fail'] or 23)),int(a['alert'] or 24)}:
            q=replay(int(a['seed']),a['direction'],float(a['dose']),a['gates'],k)
            assert int((q>.7).argmax())==int(a['if_removed_t'+str(k)])
    data=load('audit');labs=load('audit_labels');long=load('audit_long')
    pred=rules(dict(np.load('scores.npz')))
    t=labs['tau'];s=labs['screen']
    use=(t>0)&(t<25)&~labs['reversed']
    result={}
    for label,g in [('valid',use),('subgroup',s)]:
        delta=t[g]-pred['primary'][g]
        _,grp=np.unique(data['seed'][g],return_inverse=True)
        W=np.stack([np.bincount(grp,weights=w) for w in [np.ones(len(delta)),delta==1,(delta==1)|(delta==2),delta>0,
             (t[g]-pred['gap_only'][g])==1,(t[g]-pred['gate_only'][g])==1]],1)
        rng=np.random.default_rng(17011)
        bs=[]
        for _ in range(100):
            y=W[rng.integers(0,len(W),(100,len(W)))].sum(1)
            bs.extend(y[:,1:]/y[:,:1])
        val=W.sum(0)
        intervals=np.quantile(bs,[.025,.975],axis=0).T
        result[label]={k:[float(n/val[0]),*c.tolist()] for k,n,c in zip(['exact','1or2','timely','gap_exact','gate_exact'],val[1:],intervals)}
        result[label]['changes_if_horizon_192']=int(((long['tau']!=labs['tau'])&g).sum())
        result[label]['still_no_fire_by192_after_warning']=int(((long['first'][np.arange(len(g)),pred['primary']]==0)&g).sum())
        result[label]['lead_to_visible_median']=float(np.median(labs['first'][g,-1]-t[g]))
        print(label,result[label])
    result['all_changed_deadlines']=int((long['tau']!=labs['tau']).sum())
    print('changes',result['all_changed_deadlines'])
    Path('checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
