"""History-dependent intervention timing on the v0.2 synthetic nonlinear plant.

Only input activity is used by the online distribution monitor. Hidden
susceptibility and future forcing are used exclusively by the simulator and
hindsight evaluation, never by online policies.
"""
from dataclasses import dataclass, replace
from collections import deque
from itertools import combinations
import numpy as np
from .nonlinear import actions, energy, make_case, DRIVERS

WINDOW=8
WARMUP=16
FIRST=16
LAST=66
HORIZON=16
WASHOUT=8
POLICIES=("first","random_time","instant_low_activity","current_forecast",
          "squeeze","breakout","structural_squeeze","hindsight_time")
CONDITIONS=("coupled","independent","opposed")
CANDIDATES=actions()
DELTAS=np.array([[a.deltas.get(n,0.) for n in DRIVERS] for a in CANDIDATES])


@dataclass
class Monitor:
    """Streaming past-only rolling band and operational phase labels."""
    window:int=WINDOW
    warmup:int=WARMUP
    squeeze_ratio:float=.50
    z_threshold:float=3.
    min_quiet:int=2

    def __post_init__(self):
        if self.window<3 or self.warmup<self.window+1 or not 0<self.squeeze_ratio<1:
            raise ValueError("Invalid monitor parameters")
        if self.z_threshold<=0 or self.min_quiet<1:
            raise ValueError("Invalid monitor parameters")
        self.history=deque(maxlen=self.warmup)
        self.count=0
        self.reference=None
        self.quiet_count=0
        self.armed=False
        self.last_break=None

    def update(self,value):
        if not np.isfinite(value) or value<0:
            raise ValueError("Activity must be finite and nonnegative")
        t=self.count
        self.count+=1
        prev=np.asarray(list(self.history)[-self.window:],float)
        # z uses the PREVIOUS window, not a window including the excursion.
        mu=float(prev.mean()) if len(prev) else float(value)
        sigma=float(prev.std()) if len(prev)>=2 else 0.
        z=(value-mu)/max(sigma,1e-6)
        self.history.append(float(value))
        current=np.asarray(list(self.history)[-self.window:])
        width=2*float(current.std())
        if self.count==self.warmup:
            warm=list(self.history)
            ref=[2*np.std(warm[i-self.window:i])
                 for i in range(self.window,self.warmup+1)]
            self.reference=max(float(np.median(ref)),1e-6)
            self.history=deque(warm[-self.window:],maxlen=self.window)
        phase="warmup"
        if self.reference is not None and t>=self.warmup:
            quiet=width<=self.squeeze_ratio*self.reference
            if self.armed and z>=self.z_threshold:
                phase="breakout"
                self.armed=False
                self.quiet_count=0
                self.last_break=t
            elif quiet:
                self.quiet_count+=1
                if self.quiet_count>=self.min_quiet:
                    phase="squeeze"
                    self.armed=True
                else:
                    phase="normal"
            else:
                self.quiet_count=0
                if self.last_break is not None and 0<t-self.last_break<=self.window and width>=.8*self.reference:
                    phase="expansion"
                else:
                    phase="normal"
                # Disarm once the band has widened without a breakout.
                self.armed=False
        return dict(t=t,activity=float(value),past_mean=mu,past_sigma=sigma,width=width,
                    ref_width=self.reference,z=float(z),phase=phase)


@dataclass(frozen=True)
class Episode:
    nominal:object
    actual_base:object
    drivers:np.ndarray
    theta:np.ndarray
    states:np.ndarray
    quiet_start:int
    quiet_end:int
    vulnerable_start:int
    vulnerable_end:int


def make_episode(seed,condition,horizon=HORIZON):
    if condition not in CONDITIONS or not 5<=horizon<=40:
        raise ValueError("Invalid episode")
    plant,x=make_case(seed)
    rng=np.random.default_rng(seed+17000000)
    center=x[:4].copy()
    q0=np.array([center[i]*center[j] for i,j in combinations(range(4),2)])
    field0=plant.w@center+plant.q@q0
    margin=rng.uniform(.255,.315,4)
    quiet_start=int(rng.integers(22,44));quiet_end=quiet_start+18
    independent_start=int(rng.integers(FIRST,50))
    if condition=="coupled":
        vulnerable_start=quiet_start
    elif condition=="independent":
        vulnerable_start=independent_start
    else:
        vulnerable_start=quiet_start-18 if quiet_start>=FIRST+18 else quiet_end
    vulnerable_end=vulnerable_start+18
    length=LAST+horizon+WASHOUT+1
    idx=np.arange(length)
    quiet=(idx>=quiet_start)&(idx<quiet_end)
    vulnerable=(idx>=vulnerable_start)&(idx<vulnerable_end)
    # Independent zero-mean driver perturbations; volatility is observable.
    drivers=np.clip(center+rng.normal(size=(length,4))*np.where(quiet,.004,.032)[:,None],.05,.8)
    drivers[0]=center
    theta=field0+margin-.092*vulnerable[:,None]
    initial=np.concatenate((center,np.full(4,.015),
                            plant.follower_bias+.015*plant.follower_gain))
    actual=replace(plant,theta=field0+margin,energy_ref=float(energy(initial)))
    # Nominal model has constant, intermediate thresholds; no hidden window.
    nominal=replace(actual,theta=field0+margin-.035)
    states=[initial]
    for t in range(length-1):
        nxt=replace(actual,theta=theta[t]).step(states[-1])
        nxt[:4]=drivers[t+1]
        states.append(nxt)
    return Episode(nominal,actual,drivers,theta,np.stack(states),quiet_start,quiet_end,
                   vulnerable_start,vulnerable_end)


def monitor_episode(ep):
    monitor=Monitor()
    structural_monitor=Monitor()
    out=[]
    for t in range(len(ep.states)):
        # Only public driver activity, not hidden thresholds or future data.
        v=0. if t==0 else np.mean(np.abs(ep.drivers[t]-ep.drivers[t-1]))
        r=monitor.update(float(v))
        u=0. if t==0 else np.mean(np.abs(ep.states[t,4:]-ep.states[t-1,4:]))
        sr=structural_monitor.update(float(u))
        r.update(structural_phase=sr["phase"],structural_width=sr["width"],
                 structural_ref_width=sr["ref_width"],structural_z=sr["z"])
        out.append(r)
    return out


def nominal_forecasts(ep,horizon):
    """Vectorized per-time counterfactual forecasts with frozen current drivers.
    Each row uses only that time's state and the same nominal model.
    """
    times=np.arange(LAST+1)
    start=ep.states[times]
    offsets=np.vstack((np.zeros(4),DELTAS))
    z=np.repeat(start[:,None,:],len(offsets),axis=1)
    z[:,:,:4]=np.clip(z[:,:,:4]+offsets,0,1)
    impact=np.zeros((len(times),len(CANDIDATES)))
    weights=.97**np.arange(horizon)
    for wt in weights:
        z=ep.nominal.step(z)
        impact+=wt*np.mean(np.abs(z[:,1:,4:]-z[:,:1,4:]),axis=-1)
    return impact/weights.sum()


def actual_outcomes(ep,horizon):
    """Evaluation only. All (time,action) alternatives have identical forcing.
    Driver offset is maintained for the fixed follow-up, then removed.
    Compare to the actual untreated trajectory, not to the initial state.
    """
    times=np.arange(FIRST,LAST+1)
    z=np.repeat(ep.states[times,None,:],len(CANDIDATES),axis=1)
    z[:,:,:4]=np.clip(z[:,:,:4]+DELTAS,0,1)
    dose=np.sum(np.abs(z[:,:,:4]-ep.states[times,None,:4]),axis=-1)
    weights=.97**np.arange(horizon)
    impact=np.zeros_like(dose)
    tail=[]
    for step,wt in enumerate(weights,1):
        # True threshold and external drivers are explicitly matched across actions.
        p=replace(ep.actual_base,theta=ep.theta[times+step-1,None,:])
        z=p.step(z)
        z[:,:,:4]=np.clip(ep.drivers[times+step,None,:]+DELTAS,0,1)
        untreated=ep.states[times+step,None,:]
        impact+=wt*np.mean(np.abs(z[:,:,4:]-untreated[:,:,4:]),axis=-1)
        if step>horizon-5:
            tail.append((z[:,:,4:8]>.7)&(untreated[:,:,4:8]<.3))
    transitions=np.sum(np.all(np.stack(tail),axis=0),axis=-1)
    terminal=np.mean(np.abs(z[:,:,4:]-ep.states[times+horizon,None,4:]),axis=-1)
    # Separate post-removal retention proxy; never included in timing forecasts.
    z[:,:,:4]=ep.drivers[times+horizon,None,:]
    after=[]
    for step in range(horizon+1,horizon+WASHOUT+1):
        p=replace(ep.actual_base,theta=ep.theta[times+step-1,None,:])
        z=p.step(z)
        z[:,:,:4]=ep.drivers[times+step,None,:]
        if step>horizon+WASHOUT-5:
            after.append((z[:,:,4:8]>.7)&(ep.states[times+step,None,4:8]<.3))
    retained=np.sum(np.all(np.stack(tail),axis=0)&np.all(np.stack(after),axis=0),axis=-1)
    return dict(impact=impact/weights.sum(),switches=transitions,dose=dose,terminal=terminal,
                retained=retained)


def online_picks(rows,forecasts,seed):
    """An online stop rule over the permitted times; never use actual outcomes.
    Forecast threshold is fixed from the shared warmup only.
    Random timing is precommitted, not based on future observations.
    """
    best=np.argmax(forecasts,axis=1)
    maxscore=np.max(forecasts,axis=1)
    warmup_threshold=float(np.quantile(maxscore[1:FIRST],.75))
    instant_threshold=float(np.median([r["activity"] for r in rows[1:FIRST]]))*.35
    random_t=int(np.random.default_rng(seed+25000000).integers(FIRST,LAST+1))
    picks={"first":FIRST,"random_time":random_t}
    flags={"first":True,"random_time":True}
    for t in range(FIRST,LAST+1):
        predicates={"instant_low_activity":rows[t]["activity"]<=instant_threshold,
                    "current_forecast":maxscore[t]>=warmup_threshold,
                    "squeeze":rows[t]["phase"]=="squeeze",
                    "breakout":rows[t]["phase"]=="breakout",
                    "structural_squeeze":rows[t]["structural_phase"]=="squeeze"}
        for name,predicate in predicates.items():
            if name not in picks and predicate:
                picks[name]=t;flags[name]=True
    for name in POLICIES[:-1]:
        if name not in picks:
            picks[name]=LAST;flags[name]=False
    return {name:(t,int(best[t]),flags[name]) for name,t in picks.items()}


def evaluate_episode(seed,condition,horizon=HORIZON,keep_trace=False):
    ep=make_episode(seed,condition,horizon)
    observations=monitor_episode(ep)
    forecast=nominal_forecasts(ep,horizon)
    picks=online_picks(observations,forecast,seed)
    actual=actual_outcomes(ep,horizon)
    # Hindsight time upper bound conditional on the common nominal candidate selector.
    best=np.argmax(forecast[FIRST:LAST+1],axis=1)
    scores=actual["impact"][np.arange(len(best)),best]
    oracle_idx=int(np.argmax(scores))
    picks["hindsight_time"]=(FIRST+oracle_idx,int(best[oracle_idx]),True)
    rows=[]
    for name in POLICIES:
        t,j,triggered=picks[name];idx=t-FIRST
        rows.append(dict(seed=seed,condition=condition,policy=name,t=t,
                         action=CANDIDATES[j].name,triggered=int(triggered),
                         phase=observations[t]["phase"],
                         in_vulnerable_window=int(ep.vulnerable_start<=t<ep.vulnerable_end),
                         impact=float(actual["impact"][idx,j]),
                         terminal=float(actual["terminal"][idx,j]),
                         switches=int(actual["switches"][idx,j]),
                         success=int(actual["switches"][idx,j]>0),
                         retained=int(actual["retained"][idx,j]),
                         retention_success=int(actual["retained"][idx,j]>0),
                         dose=float(actual["dose"][idx,j]),
                         regret=float(scores[oracle_idx]-actual["impact"][idx,j])))
    # Diagnostics include the hidden schedule only AFTER selection for analysis.
    diag=dict(seed=seed,condition=condition,quiet_start=ep.quiet_start,quiet_end=ep.quiet_end,
              vulnerable_start=ep.vulnerable_start,vulnerable_end=ep.vulnerable_end,
              squeeze_seen=int(any(r["phase"]=="squeeze" for r in observations[FIRST:LAST+1])),
              breakout_seen=int(any(r["phase"]=="breakout" for r in observations[FIRST:LAST+1])),
              expansion_seen=int(any(r["phase"]=="expansion" for r in observations[FIRST:LAST+1])),
              structural_squeeze_seen=int(any(r["structural_phase"]=="squeeze" for r in observations[FIRST:LAST+1])),
              opportunity=int(np.any(actual["switches"]>0)))
    trace=[]
    if keep_trace:
        for r, state in zip(observations,ep.states):
            t=r["t"]
            trace.append(dict(seed=seed,condition=condition,**r,
                              output_energy=float(energy(state)),
                              structural_activity=0. if t==0 else float(np.mean(np.abs(state[4:]-ep.states[t-1,4:]))),
                              hidden_vulnerable=int(ep.vulnerable_start<=t<ep.vulnerable_end)))
    return rows,diag,trace
