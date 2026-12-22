"""Causal residual speed and heading head. Never consumes a waypoint, heading label or a floor."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from compass.features import observe
from heading_drift.arbiter import filt
HERE=Path(__file__).resolve().parent
EPS=1e-6

def prepare(o,turn,speed,a):
    raw,hd,confidence=observe(a,dict(o,turn=turn))
    ok=(raw[:,-1]>.1)&(confidence>.1)&o['valid']
    disagreement=hd*np.exp(-1j*(np.cumsum(turn)-.5*turn))
    small=np.column_stack([speed,abs(turn),turn,raw[:,[0,7,14,21,43,50,57,64,86,87,88]],
                           o['X'][:,-2:]])
    parts=[raw,o['X'][:,-2:],speed]
    for tau in (2.,8.):
        z=filt(disagreement*ok,tau)
        ph=disagreement*np.conj(z)
        parts.extend([np.column_stack([filt(c,tau) for c in small.T]),ph.real,ph.imag])
    features=np.asarray(np.column_stack(parts),np.float32)
    if not np.isfinite(features).all():raise ValueError('bad sensor features')
    # Scale any correction by motion. Preserve near-zero velocity on stops.
    amp=np.minimum(1.,speed/.8)*ok
    return features,hd,amp,ok

def standardized(x,mu,sd):
    return ((x-mu)/sd).clip(-4.,4.).astype('f')

def network(z,p):
    hidden=np.tanh(z@p['W']+p['b'])
    return hidden,np.tanh(hidden@p['R']+p['c'])

def velocity(z,p,old,amp):
    h,off=network(z,p)
    return old+amp*.60*(off[:,0]+1j*off[:,1])

@lru_cache(None)
def model():
    with np.load(HERE/'weights.npz',allow_pickle=False) as f:return dict(f)

def predict(o,d,a,p=None):
    if p is None:p=model()
    x,hd,amp,ok=prepare(o,d['turn'],d['old'],a)
    local=velocity(standardized(x,p['mu'],p['sd']),p,d['old'],amp)
    return np.where(ok,local,d['old']).astype(complex)

def replace(d,local,mode):
    if mode not in ('speed','angle','both','base'):raise ValueError('unknown correction')
    yaw=np.exp(1j*np.angle(local)) if mode in ('angle','both') else 1.
    speed=abs(local) if mode in ('speed','both') else d['old']
    return dict(d,old=speed,gyro=d['gyro']*yaw)
