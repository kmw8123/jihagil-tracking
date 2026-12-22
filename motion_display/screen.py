"""Streaming controller. Inputs are the same estimates available to PathView."""
from math import exp, isfinite
import numpy as np

POLICIES = ('momentum','release','adaptive','direct')
MAX_STEP = 1.5   # 3 m/s at two updates per second


def clip_step(move):
    return move if abs(move)<=MAX_STEP else move*(MAX_STEP/abs(move))


def confidence(z,reference,proposals,weights):
    """Spatial support near target and near current display. Both may be low."""
    if (proposals.ndim!=1 or weights.shape!=proposals.shape or not len(proposals)
            or not np.isfinite(proposals).all() or not np.isfinite(weights).all()
            or (weights<0.).any() or abs(weights.sum()-1.)>1.e-4 and weights.any()):
        raise ValueError('Malformed candidate weights')
    if not np.isfinite(z) or not np.isfinite(reference):return 0.,0.
    def mass(point):
        return float(np.exp(-.5*(abs(proposals-point)/3.)**2)@weights)
    return mass(z),mass(reference)


def clip01(x):return min(1.,max(0.,x))


class Follow:
    """Reconcile the existing display with credible measurements. All memory is causal."""
    def __init__(self,start,ref,policy):
        if policy not in POLICIES or not np.isfinite(ref) or not isfinite(start):
            raise ValueError('Invalid initialization')
        self.policy=policy
        self.pos=complex(ref)
        self.last=start
        self.floor=None
        self.reset()

    def reset(self):
        self.target=None
        self.walk=0j
        self.move=0j
        self.trust=0.

    def step(self,t,level,v,z,base,blocked,support,current):
        if (not isfinite(t) or abs(t-self.last-.5)>1.e-4 or not np.isfinite(v)
                or not isfinite(support) or not isfinite(current)
                or not isinstance(blocked,(bool,np.bool_))):
            raise ValueError('Expected one half-second of motion')
        self.last=t
        if not isfinite(level):
            self.reset()
            self.floor=None
            return complex(np.nan,np.nan)
        if not np.isfinite(base) or not np.isfinite(z):raise ValueError('Missing position')
        if self.floor!=level:self.reset()
        self.floor=level
        # Trust large distinguishable corrections and consistent small corrections.
        # Use the present temperature of the neural posterior, never evidence from labels.
        probability=clip01((support-.20)/.55)
        advantage=clip01((support-current)/.4)
        same=0. if self.target is None else exp(-.5*(abs(z-self.target-v)/2.)**2)
        confirmed=same*self.trust
        self.trust=0. if blocked else probability
        self.target=z
        gain=0. if blocked else probability*(.35+.65*max(advantage,confirmed))
        target=base
        if self.policy in ('release','adaptive'):target+=gain*(z-base)
        if self.policy=='direct':target=z
        move=target-self.pos
        if self.policy in ('momentum','adaptive'):
            # Keep current inertial motion, gently unwind correction if it changes direction.
            # Sustained corrections need no brake if they persist along the previous one.
            repair=move-v
            previous=self.move-self.walk
            oppose=(repair*previous.conjugate()).real<0.
            residual=abs(repair-previous)
            softness=(.45 if oppose else .25)*(1.-confirmed)
            # Stay on the segment joining the propagated point and this frame's target.
            damping=softness*clip01(residual)
            # If the screen alone is reversing, bleed the prior speed before switching.
            reverse=(self.move*move.conjugate()).real<-.35*abs(self.move)*abs(move)
            turning=(self.walk*v.conjugate()).real<0.
            if reverse and not turning:
                damping=max(damping,.70*(1.-confirmed))
            move=v+(1.-damping)*repair
        self.move=clip_step(move)
        self.pos+=self.move
        self.walk=v
        return self.pos


def replay(d,q,z,policies=POLICIES):
    """One common selective navigator. One small display controller per policy."""
    from gap_control.adaptive import Navigator
    initial=(d['start'][0],d['ref'].item())
    baseline=Navigator(*initial,bool(d['pressure']),'selective')
    followers={k:Follow(*initial,k) for k in policies}
    history={k:[] for k in ('prior',*policies)}
    valid=np.isfinite(d['prior']).all(1)
    level=np.where(valid,d['prior'][:,2],np.nan)
    args=zip(d['t'],level,d['active'],z,d['radio'],q['z'],q['w'],d['take'],strict=True)
    for t,l,v,target,radio,pts,w,take in args:
        row=baseline.step(t,l,v,target,radio)
        history['prior'].append(row)
        base=complex(*row[:2])
        support,current=confidence(target,base,pts,w)
        for name,f in followers.items():
            point=f.step(t,l,v,target,base,baseline.rejected or take,support,current)
            history[name].append((point.real,point.imag,row[2]))
    return {k:np.asarray(rows) for k,rows in history.items()}


def display(d,q,z,policy='adaptive'):
    """Return an N x 3 path with the base screen floors, before optional floor support."""
    return replay(d,q,z,(policy,))[policy]
