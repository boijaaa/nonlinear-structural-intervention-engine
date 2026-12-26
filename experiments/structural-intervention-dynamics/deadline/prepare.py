from locate import *
from sie.core import Edge, State, Model, Explorer
from sie.core import Action as OldAction

def direct(p,x,acts):
    edges=tuple(Edge('d'+str(j),'g'+str(i),float(p.w[i,j])) for i in range(4) for j in range(4) if p.w[i,j])
    edges+=tuple(Edge('g'+str(i),'g'+str(i),float(p.self_gain[i])) for i in range(4))
    edges+=tuple(Edge('g'+str(int(g)),'n'+str(i),float(p.follower_gain[i])) for i,g in enumerate(p.followers))
    from nlsie.nonlinear import NAMES, DRIVERS
    model=Model(State(dict(zip(NAMES,map(float,x))),edges),manipulable=DRIVERS,horizon=24,damping=.8)
    paths=[]
    for a in acts:
        path=Explorer(model).predict(OldAction(a.name,a.deltas,cost=.1)).trajectory
        paths.append([[path[min(t,len(path)-1)][k] for k in NAMES] for t in range(25)])
    return np.array(paths)[:,:,4:]-x[4:]

def data_for(seed,sets):
    p,x=make_case(seed)
    acts=[pulses([dose],[D[d]])[0] for d,dose,_ in sets]
    sr=direct(p,x,acts)
    y=rollout(p,x,acts,24)
    nr=y[1:,:,4:]-y[:1,:,4:]
    flags=[]
    for j,(_,_,targets) in enumerate(sets):
        v=y[j+1][:,4:8][:,targets]
        ok=x[4:8][targets]<.3
        if len(targets)==4:ok=ok & (y[0,-5:,4:8]<.30).all(0)
        flags.append(((v>.70)&ok[None,:]).sum(1))
    return dict(gap=np.abs(sr-nr).mean(-1),mean=np.abs((sr+nr)*.5).mean(-1),
                count=np.array(flags),level=y[1:,:,4:8].mean(-1),gates=y[1:,:,4:8],nl=np.abs(nr).mean(-1))
def get_rows(path='matched.csv'):
    return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def run(row):
    d=next(j for j,a in enumerate(D) if a.name.split(':')[0]==row['direction'])
    groups=[int(n[1]) for n in row['gates_expected'].split(',')]
    sets=[(d,float(row[k]),groups) for k in ['from_exclusive','to_inclusive']]
    return data_for(int(row['seed']),sets)
def join(rows):
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}
def orig(seed):
    return data_for(seed,[(d,.1,[0,1,2,3]) for d in range(10)])
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        z=join(list(pool.map(run,get_rows())))
        np.savez('bands.npz',**z)
        np.savez('base.npz',**join(list(pool.map(orig,range(10000,10100)))))
