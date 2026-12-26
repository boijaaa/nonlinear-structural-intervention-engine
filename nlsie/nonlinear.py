"""Synthetic nonlinear intervention laboratory; no learned causal claims."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .core import Action, Edge, Explorer, Model, State

N_DRIVER = 4
N_GATE = 4
N = 100
DRIVERS = tuple(f"d{i}" for i in range(N_DRIVER))
GATES = tuple(f"g{i}" for i in range(N_GATE))
NAMES = DRIVERS + GATES + tuple(f"n{i}" for i in range(N-8))


def energy(x):
    """Bounded diagnostic on [0,1]^N, not the old unit-sphere energy.
    RMS distance to the consensus subspace; entropy of component magnitudes.
    Both terms normalized to [0,1]; zero vector entropy convention = 0.
    """
    x = np.asarray(x, dtype=float)
    mismatch = 2 * np.std(x, axis=-1)
    total = x.sum(axis=-1, keepdims=True)
    p = np.divide(x, total, out=np.zeros_like(x), where=total > 0)
    entropy = -np.sum(p * np.log(np.maximum(p, 1e-300)), axis=-1) / np.log(x.shape[-1])
    return .5*mismatch + .5*entropy


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


@dataclass(frozen=True)
class Plant:
    w: np.ndarray   # driver -> gate (4 x 4)
    q: np.ndarray   # pairwise interaction coefficients (4 x 6)
    theta: np.ndarray
    self_gain: np.ndarray
    followers: np.ndarray  # follower -> source gate (92,)
    follower_gain: np.ndarray
    follower_bias: np.ndarray
    energy_ref: float
    energy_gain: float = .45
    sharpness: float = 22.
    rate: float = .45

    def step(self, x, *, interactions=True, energy_feedback=True):
        x = np.asarray(x, dtype=float)
        d, g = x[..., :4], x[..., 4:8]
        pair = np.stack([d[..., i]*d[..., j] for i,j in combinations(range(4),2)], axis=-1)
        field = d @ self.w.T + g*self.self_gain - self.theta
        if interactions:
            field += pair @ self.q.T
        # Center the omitted quadratic contribution at the reference drivers in the
        # ablation model separately (see ablated_plant); not here.
        if energy_feedback:
            field += self.energy_gain*(energy(x)-self.energy_ref)[..., None]
        target_g = sigmoid(self.sharpness * field)
        target_n = self.follower_bias + self.follower_gain * g[..., self.followers]
        return np.concatenate((d, (1-self.rate)*g+self.rate*target_g,
                               (1-self.rate)*x[..., 8:]+self.rate*target_n), axis=-1)

    def old_explorer(self, x, horizon):
        edges = [Edge(DRIVERS[j], GATES[i], float(self.w[i,j]))
                 for i in range(4) for j in range(4) if self.w[i,j] != 0]
        edges += [Edge(GATES[i], GATES[i], float(self.self_gain[i])) for i in range(4)]
        edges += [Edge(GATES[g], NAMES[8+i], float(self.follower_gain[i]))
                  for i,g in enumerate(self.followers)]
        return Explorer(Model(State(dict(zip(NAMES, map(float,x))), tuple(edges)),
                              manipulable=DRIVERS, horizon=horizon, damping=.8))


def make_case(seed):
    """Pre-specified randomized graph family; thresholds intentionally near transition.
    This is a designed stress test, not a sample of natural cognitive systems.
    """
    rng = np.random.default_rng(seed)
    d = rng.uniform(.25,.55,4)
    w = rng.uniform(.05,.85,(4,4))
    q = rng.uniform(-.45,1.05,(4,6))
    # Keep some cross-driver structure sparse.
    w *= rng.random((4,4)) < .65
    q *= rng.random((4,6)) < .45
    self_gain = rng.uniform(.55,.75,4)
    p = np.array([d[i]*d[j] for i,j in combinations(range(4),2)])
    theta = w@d + q@p + .08*self_gain + rng.uniform(.065,.22,4)
    followers = rng.permutation(np.repeat(np.arange(4),23))
    follower_gain = rng.uniform(.45,.85,92)
    follower_bias = rng.uniform(.03,.12,92)
    x = np.concatenate((d,np.full(4,.06),follower_bias+.06*follower_gain))
    plant = Plant(w,q,theta,self_gain,followers,follower_gain,follower_bias,float(energy(x)))
    # Establish pre-intervention baseline without adjusting the thresholds.
    for _ in range(100):
        x = plant.step(x)
    return plant,x


def actions():
    """Fixed L1 dose: four single pulses and six simultaneous half-dose pairs."""
    singles = [Action(f"{n}:+0.10",{n:.10},cost=.10) for n in DRIVERS]
    pairs = [Action(f"{a}+{b}:+0.05 each",{a:.05,b:.05},cost=.10)
             for a,b in combinations(DRIVERS,2)]
    return singles+pairs


def initial_batch(x, candidates):
    out = np.repeat(np.asarray(x)[None,:],len(candidates)+1,axis=0)
    for row,a in enumerate(candidates,1):
        if not set(a.deltas)<=set(DRIVERS) or a.connect or a.disconnect or a.observe or a.reframe:
            raise ValueError("Nonlinear lab supports only driver state interventions")
        for key,value in a.deltas.items():
            if not np.isfinite(value) or not -1<=value<=1:
                raise ValueError("Invalid intervention")
            idx = DRIVERS.index(key)
            out[row,idx] = np.clip(out[row,idx]+value,0,1)
    return out


def local_linear_step(plant,x):
    """Finite-difference tangent model at the pre-intervention state."""
    h=1e-6
    base=plant.step(x)
    eye=np.eye(len(x))*h
    jac=(plant.step(x+eye)-plant.step(x-eye))/(2*h)
    return lambda z: np.clip(base+(z-x)@jac,0,1)


def rollout(plant,x,candidates,horizon=24,mode="full"):
    if horizon<1:
        raise ValueError("horizon must be positive")
    state=initial_batch(x,candidates)
    if mode=="linearized":
        step=local_linear_step(plant,x)
    elif mode=="no_interaction":
        # Match the unperturbed driver input exactly before removing q terms.
        from dataclasses import replace
        d=x[:4]
        pair=np.array([d[i]*d[j] for i,j in combinations(range(4),2)])
        ablated=replace(plant,theta=plant.theta-plant.q@pair)
        step=lambda z: ablated.step(z,interactions=False)
    elif mode=="no_energy":
        # Hold global feedback at its pre-intervention value (locally matched).
        from dataclasses import replace
        ablated=replace(plant,theta=plant.theta-plant.energy_gain*(energy(x)-plant.energy_ref))
        step=lambda z: ablated.step(z,energy_feedback=False)
    elif mode=="full":
        step=plant.step
    else:
        raise ValueError("Unknown mode")
    history=[state.copy()]
    for _ in range(horizon):
        state=step(state)
        history.append(state.copy())
    return np.stack(history,axis=1)


def metrics(trajectories,candidates,discount=.97):
    """Counterfactual effect with direct drivers excluded from all impact metrics."""
    if not 0 < discount <= 1:
        raise ValueError("Invalid discount")
    baseline=trajectories[0]
    delta=trajectories[1:,:,4:]-baseline[None,:,4:]
    distance=np.mean(np.abs(delta),axis=-1)
    weights=discount**np.arange(distance.shape[1]-1)
    impact=np.average(distance[:,1:],axis=1,weights=weights)
    tail=min(5,trajectories.shape[1]-1)
    # Operational regime switch: baseline consistently low, intervention consistently high.
    # Not a mathematical bifurcation estimate.
    base_low=np.all(baseline[-tail:,4:8]<.3,axis=0)
    switched=np.sum(np.all(trajectories[1:,-tail:,4:8]>.7,axis=1)&base_low,axis=1)
    dose=np.sum(np.abs(trajectories[1:,0,:4]-baseline[0,:4]),axis=1)
    # Auxiliary novelty of the active-gate set; not used to rank candidates.
    a=trajectories[1:,-1,4:8]>.7
    b=baseline[-1,4:8]>.7
    union=np.sum(a|b,axis=1)
    regime_jaccard=np.divide(np.sum(a^b,axis=1),union,
                             out=np.zeros_like(union,dtype=float),where=union>0)
    return {"impact":impact,"score":impact/(dose+1e-9),"first_step":distance[:,1],
            "terminal":distance[:,-1],"switches":switched,
            "energy_delta":energy(trajectories[1:,-1])-energy(baseline[-1]),
            "dose":dose,"regime_jaccard":regime_jaccard}


def interaction_gain(plant,x,horizon=24):
    """Paired finite difference with the correct half-dose single controls."""
    half=[Action(n,{n:.05},cost=.05) for n in DRIVERS]
    pairs=actions()[4:]
    t=rollout(plant,x,half+pairs,horizon)
    out=[]
    for idx,(i,j) in enumerate(combinations(range(4),2)):
        residual=t[1+4+idx,:,4:]-t[1+i,:,4:]-t[1+j,:,4:]+t[0,:,4:]
        out.append(float(np.mean(np.abs(residual[1:]))))
    return out


def bistability_probe(plant,x,steps=120):
    """Same fixed drivers, different gate initializations; finite-horizon diagnostic."""
    low=x.copy(); high=x.copy()
    low[4:8]=.01; high[4:8]=.99
    low[8:]=plant.follower_bias+.01*plant.follower_gain
    high[8:]=plant.follower_bias+.99*plant.follower_gain
    z=np.stack([low,high])
    for _ in range(steps):
        z=plant.step(z)
    return int(np.sum((z[0,4:8]<.3)&(z[1,4:8]>.7)))
