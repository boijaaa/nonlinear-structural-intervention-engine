"""Time sensitivity, directional transition resistance, and interaction learning.

Synthetic, resettable calibration trials; unknown graph and deployment forcing
are NOT provided to the selector. All feature ablations share the same probes.
"""
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
from .nonlinear import make_case, energy
from .temporal import (Episode, monitor_episode, actual_outcomes, FIRST, LAST,
                       HORIZON, WASHOUT, CANDIDATES, DELTAS, CONDITIONS)

PAIRS=tuple(combinations(range(4),2))
N_ACTION=len(CANDIDATES)
PROBE_DOSES=(.025,.05)
PAIR_DOSE=.05
PROBE_HORIZON=8
RESISTANCE_RESPONSE=.015
CONTEXTS=("reference","low_variability")
FINAL_DOSE=.1
# Two contexts: 4 directions x 2 levels + 3 pair probes at .05.
PROBE_COUNT=2*(4*len(PROBE_DOSES)+3)
PROBE_COST=2*(4*sum(PROBE_DOSES)+3*PAIR_DOSE)
TOTAL_COST=PROBE_COST+FINAL_DOSE
TIMES=np.arange(FIRST,LAST+1)

@dataclass(frozen=True)
class Calibration:
    # context, direction, dose
    single:np.ndarray
    # context, pair (NaN = unobserved)
    pair_signed:np.ndarray
    pair_nonadditive:np.ndarray
    pair_impact:np.ndarray
    cost:float
    rows:tuple

@dataclass(frozen=True)
class Observations:
    """Only observable states, drive changes, phase labels, never graph coefficients."""
    states:np.ndarray
    monitor:tuple


def hidden_graph(seed):
    p,x=make_case(seed)
    rng=np.random.default_rng(seed+4100000)
    # Unknown directional attenuation, sparse edges, and pair-specific gains.
    attenuation=rng.uniform(.3,1.,4)
    qscale=np.array([np.sqrt(attenuation[i]*attenuation[j]) for i,j in PAIRS])
    p=replace(p,w=p.w*attenuation,q=p.q*qscale)
    center=x[:4].copy()
    pair=np.array([center[i]*center[j] for i,j in PAIRS])
    margin=rng.uniform(.235,.305,4)
    threshold=p.w@center+p.q@pair+margin
    initial=np.concatenate((center,np.full(4,.015),p.follower_bias+.015*p.follower_gain))
    return replace(p,theta=threshold,energy_ref=float(energy(initial))),center,initial


def trial(graph_seed,trial_seed,condition,horizon=HORIZON):
    if condition not in CONDITIONS:raise ValueError("unknown condition")
    p,center,initial=hidden_graph(graph_seed)
    rng=np.random.default_rng(trial_seed)
    low_start=int(rng.integers(22,44));low_end=low_start+18
    independent_start=int(rng.integers(FIRST,50))
    if condition=="coupled":sensitive_start=low_start
    elif condition=="independent":sensitive_start=independent_start
    else:sensitive_start=low_start-18 if low_start>=FIRST+18 else low_end
    sensitive_end=sensitive_start+18
    idx=np.arange(LAST+horizon+WASHOUT+1)
    quiet=(idx>=low_start)&(idx<low_end)
    sensitive=(idx>=sensitive_start)&(idx<sensitive_end)
    drivers=np.clip(center+rng.normal(size=(len(idx),4))*np.where(quiet,.004,.032)[:,None],.05,.8)
    drivers[0]=center
    theta=p.theta-.092*sensitive[:,None]
    states=[initial.copy()]
    for t in range(len(idx)-1):
        nxt=replace(p,theta=theta[t]).step(states[-1])
        nxt[:4]=drivers[t+1]
        states.append(nxt)
    # nominal member retained for the v0.3 data container, NOT used by learners.
    return Episode(p,p,drivers,theta,np.stack(states),low_start,low_end,sensitive_start,sensitive_end)


def observe(ep):
    # Drop hidden graph, schedule and post-horizon data from policy inputs.
    return Observations(ep.states[:LAST+1].copy(),tuple(monitor_episode(ep)[:LAST+1]))


def probe(ep,t,offset):
    """Calibration on an independently reset copy at t, matched untreated trace.
    Returns realized dose, integrated response and signed downstream trajectory.
    """
    offset=np.asarray(offset,float)
    x=ep.states[t].copy()
    x[:4]=np.clip(x[:4]+offset,0,1)
    dose=float(np.abs(x[:4]-ep.states[t,:4]).sum())
    delta=[]
    for k in range(1,PROBE_HORIZON+1):
        x=replace(ep.actual_base,theta=ep.theta[t+k-1]).step(x)
        x[:4]=np.clip(ep.drivers[t+k]+offset,0,1)
        delta.append(x[4:]-ep.states[t+k,4:])
    d=np.asarray(delta)
    impact=float(np.mean(np.abs(d)))
    return dose,impact,d


def calibrate(graph_seed,condition):
    """No deployment trace is used. Fixed budget, pair choice adapts to singles.
    Reference and low-variability trials are separate realizations of the graph.
    """
    single=np.zeros((2,4,2))
    signed=np.full((2,6),np.nan);nonadd=signed.copy();pi=signed.copy()
    rows=[];cost=0.
    for c in range(2):
        ep=trial(graph_seed,graph_seed*31+7000001+c,condition)
        obs=observe(ep)
        t=FIRST if c==0 else next((i for i in TIMES if obs.monitor[i]["phase"]=="squeeze"),LAST)
        low_vectors=[]
        for j in range(4):
            for k,dose in enumerate(PROBE_DOSES):
                offset=np.zeros(4);offset[j]=dose
                realized,y,vec=probe(ep,t,offset)
                cost+=realized;single[c,j,k]=y
                if k==0:low_vectors.append(vec)
                rows.append(dict(graph_seed=graph_seed,context=CONTEXTS[c],t=int(t),
                                 action=f"d{j}",dose=realized,impact=y,
                                 signed_interaction="",nonadditive_residual=""))
        # Stratified adaptive pair choice: highest, middle and lowest summed
        # observed low-dose effects. Stable tie behavior; no true pair responses.
        rank=sorted(range(6),key=lambda k:(sum(single[c,j,0] for j in PAIRS[k]),k))
        chosen=[rank[-1],rank[2],rank[0]]
        for k in chosen:
            i,j=PAIRS[k];offset=np.zeros(4);offset[i]=offset[j]=PAIR_DOSE/2
            realized,y,vec=probe(ep,t,offset)
            cost+=realized;pi[c,k]=y
            signed[c,k]=y-single[c,i,0]-single[c,j,0]
            nonadd[c,k]=float(np.mean(np.abs(vec-low_vectors[i]-low_vectors[j])))
            rows.append(dict(graph_seed=graph_seed,context=CONTEXTS[c],t=int(t),
                             action=f"d{i}+d{j}",dose=realized,impact=y,
                             signed_interaction=float(signed[c,k]),nonadditive_residual=float(nonadd[c,k])))
    return Calibration(single,signed,nonadd,pi,cost,tuple(rows))


def resistance(single,threshold=RESISTANCE_RESPONSE):
    """Smallest tested dose meeting an operational propagation threshold.
    Censored entries mean no crossing on the measured grid, not infinity.
    """
    single=np.asarray(single,float)
    meets=single>=threshold
    r=np.where(meets[...,0],PROBE_DOSES[0],PROBE_DOSES[1])
    censored=~np.any(meets,axis=-1)
    return r,censored.astype(float)


def features(obs,cal):
    """Four feature blocks, per eligible time and candidate.
    The caller may remove blocks; none reads labels, graph parameters or future.
    All observation features at t use only t or prefix, plus prior trials.
    """
    if len(obs.states)<=LAST or len(obs.monitor)<=LAST:raise ValueError("observation length")
    x=obs.states[TIMES]
    state=x[:,4:]
    cand=DELTAS/FINAL_DOSE
    cnt=np.sum(cand>0,axis=1)
    n=len(TIMES)
    def timecol(v):return np.broadcast_to(np.asarray(v)[:,None,None],(n,N_ACTION,1))
    def candcols(v):return np.broadcast_to(np.asarray(v)[None,:,:],(n,N_ACTION,np.asarray(v).shape[-1]))
    def constant(v):return np.broadcast_to(np.asarray(v)[None,None,:],(n,N_ACTION,len(v)))
    def combine(*xs):return np.concatenate(xs,axis=-1)
    phase=np.array([obs.monitor[t]["phase"]=="squeeze" for t in TIMES],float)
    large=np.array([obs.monitor[t]["phase"]=="breakout" for t in TIMES],float)
    phase_expanded=np.array([obs.monitor[t]["phase"]=="expansion" for t in TIMES],float)
    width=np.array([obs.monitor[t]["width"]/max(obs.monitor[t]["ref_width"] or 1e-6,1e-6) for t in TIMES])
    z=np.clip([obs.monitor[t]["z"] for t in TIMES],-8,8)
    activity=np.array([obs.monitor[t]["activity"] for t in TIMES])
    # Baseline: observable state summaries and action direction only.
    candidate_d=x[:,:4]@cand.T
    base=combine(timecol(state.mean(axis=1)),timecol(state.std(axis=1)),
                 timecol(np.mean(state>.7,axis=1)),timecol(energy(x)),
                 candidate_d[...,None],candcols(cnt[:,None]),candcols(cand))
    # Time-specific features: aggregation of historical probe responses is
    # permitted, but no direction-specific resistance information in this block.
    avg=cal.single.mean(axis=(1,2))
    temporal=combine(timecol((TIMES-FIRST)/(LAST-FIRST)),timecol(phase),timecol(large),
                     timecol(phase_expanded),timecol(np.clip(width,0,8)),timecol(z),
                     timecol(activity),constant(avg),timecol(phase*avg[1]+(1-phase)*avg[0]),
                     timecol(phase*(avg[1]-avg[0])))
    r,cens=resistance(cal.single)
    # Direction features retain the censored flag and the two observed responses.
    directional=np.stack([r,cens,cal.single[:,:,0],cal.single[:,:,1],
                         (cal.single[:,:,1]-cal.single[:,:,0])/(PROBE_DOSES[1]-PROBE_DOSES[0])],axis=-1)
    aggregates=np.einsum('aj,cjf->caf',cand,directional)
    # Interact with observable phase only when the temporal block is enabled;
    # independently measured resistance block itself uses pooled contexts.
    resist=candcols(np.concatenate((aggregates[0],aggregates[1],
                                    aggregates.mean(axis=0)),axis=-1))
    # A pair may be unprobed: explicit mask, no pretending that missing = zero.
    pair_features=np.zeros((2,N_ACTION,4))
    for c in range(2):
        for k in range(6):
            if np.isfinite(cal.pair_signed[c,k]):
                pair_features[c,4+k]=[1.,cal.pair_signed[c,k],cal.pair_nonadditive[c,k],cal.pair_impact[c,k]]
    inter=candcols(np.concatenate((pair_features[0],pair_features[1]),axis=-1))
    # Context-conditioned combination is available only in models with BOTH blocks.
    blend=(1-phase[:,None,None])*aggregates[0][None,:,:]+phase[:,None,None]*aggregates[1][None,:,:]
    iblend=(1-phase[:,None,None])*pair_features[0][None,:,:]+phase[:,None,None]*pair_features[1][None,:,:]
    return {"base":base,"T":temporal,"R":resist,"I":inter,"TR":blend,"TI":iblend}


FEATURE_SETS={"base":("base",),"time":("base","T"),"resistance":("base","R"),
              "interaction":("base","I"),"time_resistance":("base","T","R","TR"),
              "full":("base","T","R","I","TR","TI")}

def matrix(blocks,name):
    return np.concatenate([blocks[k] for k in FEATURE_SETS[name]],axis=-1)

@dataclass(frozen=True)
class Ridge:
    mean:np.ndarray
    scale:np.ndarray
    coefficients:np.ndarray
    intercept:float
    def predict(self,x):
        return np.clip((x-self.mean)/self.scale@self.coefficients+self.intercept,0,1)


def fit(x,y,penalty=10.):
    x=np.asarray(x,float);y=np.asarray(y,float)
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    z=(x-mean)/scale
    intercept=float(y.mean())
    a=z.T@z+penalty*np.eye(z.shape[1])
    coef=np.linalg.solve(a,z.T@(y-intercept))
    return Ridge(mean,scale,coef,intercept)


def stop(scores,threshold):
    """Only the first threshold crossing is used, with a fixed final-time fallback."""
    for i,row in enumerate(scores):
        j=int(np.argmax(row))
        if row[j]>=threshold or i==len(scores)-1:return i,j
    raise ValueError("empty scores")
