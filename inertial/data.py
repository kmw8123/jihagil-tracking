"""Exact 211 input features on the causal 2 Hz grid, without private cache dependencies."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.signal import lfilter
from . import motion, attitude
from .motion import at

HERE = Path(__file__).resolve().parent
WIDTH = 25 * 6
SEED = 548017

def check(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def features(raw):
    o = motion.encode(raw, 0.)
    turn = attitude.propagate(raw, 0., o["t"])
    # The imported MLP and the absolute heading are not used by the CNN arm.
    cols = [j + b for b in (0, 43) for j in [0, 1, 2, 7, 8, 9, 14, 15, 16, 21, 22, 23, *range(28, 43)]]
    return dict(t=o["t"], x=o["X"][:, cols].astype("f"), turn=turn, valid=o["valid"],
                p=o["p"], hasgyro=bool(len(raw["GYRO"])))

def waveform(raw, t):
    # The newest of the 25 samples is delivered at the current tick boundary.
    grid = (t[:,None] - np.arange(24,-1,-1)[None,:]/50.).ravel()
    a, av = at(raw['ACCE'],grid,.16)
    g, gv = at(raw['GYRO'],grid,.16)
    gravity = lfilter([.055],[1,-.945],a,axis=0)
    norm = lambda x: np.linalg.norm(x,axis=1)
    u = gravity / np.maximum(.01,norm(gravity))[:,None]
    az = (a*u).sum(1)
    waves = np.column_stack((norm(a)-9.80665,az-9.80665,norm(a-az[:,None]*u),
                              norm(np.diff(a,axis=0,prepend=a[:1])),norm(g),(g*u).sum(1)))
    waves[~av,:4] = 0
    waves[~gv,4:] = 0
    return (np.sign(waves)*np.log1p(np.abs(waves))).reshape(len(t),-1)

def encode(w, raw):
    p = w["p"]
    valid = np.isfinite(p)&(p>0)
    h = -8434.5*np.log(np.where(valid,p,1000.)/1000.)
    def rise(lag):
        j = np.maximum(np.arange(1,len(p))-lag,0)
        return np.where(valid[1:]&valid[j],np.clip(h[1:]-h[j],-5,5),0)
    turn = w['turn']
    x = np.column_stack((waveform(raw,w['t']), w["x"], w['valid'],
                         rise(2),rise(6),valid[1:],turn,np.abs(turn),
                         np.full(len(turn),float(w['hasgyro'])))).astype('f')
    check(np.isfinite(x).all() and x.shape[1]==WIDTH+61, 'Feature shape')
    return x
