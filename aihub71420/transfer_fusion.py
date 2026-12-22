"""Causal, horizontal-only insertion immediately before the existing display controller."""
from functools import lru_cache
import json
import joblib
import numpy as np
from .transfer_train import hashfile
from .transfer_data import attributes,observe,current_ticks
from .importer import ROOT

NAMES=('eulji','local','augmented','no_mag')


@lru_cache(maxsize=5)
def load_map(year):
    meta=json.loads((ROOT/'walking-fit.json').read_text('utf8'))
    path=ROOT/f'walking-{year}.joblib'
    if hashfile(path)!=meta['training'][year]['atlas_sha256']:
        raise ValueError('Training atlas changed')
    return joblib.load(path)


@lru_cache(maxsize=1)
def weights():
    meta=json.loads((ROOT/'walking-fit.json').read_text('utf8'))
    path=ROOT/'walking-detectors.joblib'
    if hashfile(path)!=meta['detectors_sha256']:
        raise ValueError('Model changed')
    return joblib.load(path)


def scores(m,x):
    raw=x.reshape(-1,x.shape[-1])
    ai=m['eulji'].predict(raw)
    local=m['local'].predict(raw)
    both=m['augmented'].predict(np.column_stack((raw,ai)))
    radio=raw.copy()
    radio[:,15:17]=np.nan
    return dict(eulji=ai,local=local,augmented=both,no_mag=m['eulji'].predict(radio))


def estimate(cos,loc,raw):
    # The top local cluster is chosen without the current floor or current position.
    z=loc[:,:,1]+1j*loc[:,:,2]
    f=loc[:,:,0]
    support=(cos>0)*np.clip(raw.reshape(cos.shape),0.,1.)**2
    kernel=np.exp(-.5*(abs(z[:,:,None]-z[:,None,:])/3.)**2)*(f[:,:,None]==f[:,None,:])
    votes=np.einsum('ijk,ik->ij',kernel,support)
    row=np.arange(len(z))
    best=np.where(support>0,votes,-1.).argmax(1)
    w=kernel[row,best]*support
    mass=w.sum(1)
    confidence=mass/support.sum(1).clip(1.e-9)
    pos=(z*w).sum(1)/mass.clip(1.e-9)
    good=(mass>1.e-6)&(cos[:,0]>.10)
    return np.c_[np.where(good,f[row,best],np.nan),pos.real,pos.imag,np.where(good,confidence,0.)]


def proposals(year,ev,t):
    ticks,sel=current_ticks(t,ev.t)
    out={k:np.full((len(t),4),np.nan) for k in NAMES}
    if len(ticks):
        keys,atlas=load_map(year)
        signal=ev.signal(keys).take(sel)
        for block,cos,loc,x in attributes(atlas,signal):
            for name,y in scores(weights(),x).items():
                out[name][ticks[block]]=estimate(cos,loc,y)
    return out,len(ticks)


class RadioUpdate:
    """One independent observation per callback. No reuse after a change in floor."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.floor=None
        self.age=0
        self.gain=0.
        self.fix=None

    def step(self,floor,velocity,goal,skip,observation):
        if not np.isfinite(floor) or not np.isfinite(goal) or skip:
            self.reset()
            return goal
        if self.floor!=floor:
            self.reset()
            self.floor=floor
        if self.fix is not None:
            self.fix+=velocity
            self.age+=1
            if self.age>10:
                self.reset()
                self.floor=floor
        measured,x,y,q=observation
        if np.isfinite(measured):
            # A floor conflict can veto this helper but cannot force a floor transition.
            if measured!=floor or not np.isfinite(x+y+q):
                self.reset()
                return goal
            obs=complex(x,y)
            if abs(obs-goal)>12.:
                self.reset()
                return goal
            agree=self.fix is not None and abs(obs-self.fix)<=3.
            self.fix=obs
            self.age=0
            self.gain=min(1.,max(0.,(q-.22)/.50))*(.55 if agree else .32)
        if self.fix is None or self.gain==0.:
            return goal
        delta=self.fix-goal
        # Taper out past 6 m and let older scans expire as the user walks.
        g=self.gain*max(0.,min(1.,(12.-abs(delta))/6.))*(1.-self.age/11.)
        return goal+delta*min(g,2.5/max(.01,abs(delta)))


def apply(prior,active,goal,take,obs):
    tracker=RadioUpdate()
    level=np.where(np.isfinite(prior).all(1),prior[:,2],np.nan)
    return np.array([tracker.step(*args) for args in zip(level,active,goal,take,obs,strict=True)])
