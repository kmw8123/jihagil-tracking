"""Live display decision. Floor and upstream estimates are immutable."""
from math import isfinite
import numpy as np
from aihub71420.glide import glide
from .audit import admissible

POLICIES=('now','future','single','cautious','fixed','direct','smooth','agreement')


def votes(a,scores,policy):
    if policy not in POLICIES:
        raise ValueError('Unsupported policy')
    if policy in ('fixed','smooth','agreement'):
        # Select on the confidence of the learned field matcher without a timing model.
        score=a['confidence']-.45
        if policy=='agreement':
            # Both fitted models must rule out a predicted net loss.
            score=np.where(np.minimum(scores['route_future'],scores['session_future'])>=0.,score,-1.)
        return score
    key='now' if policy=='now' else 'future'
    return (scores['route_'+key]+scores['session_'+key])*.5


class TimedFollow:
    """Use a short-lived inertial continuation when the gain exceeds a safety margin."""
    def __init__(self,policy):
        if policy not in POLICIES:
            raise ValueError('Unknown action')
        self.policy=policy
        self.limit=.22 if policy=='cautious' else .12
        self.pos=None
        self.floor=None
        self.reset()

    def reset(self):
        self.aim=None
        self.ttl=0

    def step(self,original,v,allowed,valid,z,gain):
        f=original[2]
        base=complex(*original[:2])
        if not isfinite(f) or not np.isfinite(base):
            self.pos=None
            self.floor=None
            self.reset()
            return tuple(original),False,False
        if self.floor!=f or not allowed:
            self.reset()
        if self.pos is None:
            self.pos=base
            self.floor=f
            return tuple(original),False,False
        if not np.isfinite(v):
            raise ValueError('Invalid step')
        can=allowed and self.floor==f
        self.floor=f
        if self.aim is not None:
            self.aim+=v
            self.ttl-=1
            if self.ttl<0:
                self.reset()
        fire=can and valid and isfinite(gain) and gain>self.limit and np.isfinite(z)
        if fire:
            if self.aim is None:
                self.aim=z
            elif abs(self.aim-z)<=4.:
                self.aim+=.35*(z-self.aim)
            else:
                # Two incompatible high-scoring proposals do not corroborate one another.
                self.reset()
                fire=False
            if fire:
                self.ttl=0 if self.policy=='single' else 12
        elif self.aim is not None and valid and gain<-.10 and abs(z-self.aim)<4.:
            self.reset()
        tracking=self.aim is not None
        target=self.aim if tracking else base
        diff=target-self.pos
        bound=1. if tracking and abs(v)<.2 else 1.5
        self.pos+=diff*min(1.,bound/max(.001,abs(diff)))
        return (self.pos.real,self.pos.imag,f),fire,tracking


def render(w,original,a,eligible,scores,policy):
    control=TimedFollow(policy)
    gain=votes(a,scores,policy)
    if policy=='direct':
        # Control matched to how training labels compare against the proxy screen.
        original=w['screen']
    rows=[control.step(*x) for x in zip(original,w['active'],admissible(w,a),
          eligible,a['position'],gain,strict=True)]
    view,fire,tracking=(np.asarray(u) for u in zip(*rows))
    if policy in ('smooth','agreement'):
        # No new intervention when the proposal and the original display coincide.
        z=view[:,0]+1j*view[:,1]
        diff=abs(z-original[:,0]-1j*original[:,1])
        view=glide(dict(w,screen=original),z,np.where(diff>1.e-6,.34,0.))
    return view,fire,tracking
