from predict import *
from prepare import data_for
from nlsie.nonlinear import make_case
from deadlines import one
import csv
def replay(seed,dr,dose,gates,cut):
    p,x=make_case(seed)
    j=[int(k[1:]) for k in dr.split('+')]
    tg=[4+int(k[1:]) for k in gates.split(',')]
    old=x[j].copy();x[j]+=dose/len(j);q=[]
    for t in range(97):
        q.append(sorted(x[tg])[-2])
        if t==cut:x[j]=old
        if t<96:x=p.step(x)
    return np.array(q)
def example():
    seed=1610035
    data=data_for(seed,[(3,.05,[1,3])])
    z=dict(gap=data['gap'],levels=data['gates'],gates=np.array(['g1,g3']),dose=np.array([.05]))
    row=(seed,'d3',.05,'g1,g3',z['levels'][0])
    times=one(row)
    tau=np.flatnonzero(times)[0]
    model=train(inputs(load('fresh','new')),load('fresh_labels','new_labels'),'mix')
    p=score(model,z,'mix')
    print('reference',tau,times,'alarm',alarm(p,.25),p[0].round(3))
    assert np.array_equal(load('audit')['levels'].shape[1:],(25,4))
    u=np.column_stack([replay(*row[:4],k) for k in [-1,tau-1,tau]])
    with open('example.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['t','unchanged','remove_last_safe','remove_critical','alert_score','fire_time_if_removed'])
        for t,vs in enumerate(u):
            w.writerow([t,*vs,p[0,t-1] if 1<=t<=23 else '',times[t] if t<=24 else ''])
if __name__=='__main__':example()
