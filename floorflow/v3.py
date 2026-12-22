"""Pressure as supervision, never an input to the no-barometer estimator."""
from functools import lru_cache
import json
import numpy as np
from scipy.special import softmax
from . import model
from floors.model import smooth
from recovery.guard import guarded

@lru_cache(maxsize=1)
def weights():
    return json.loads((model.HERE/'teacher_v3.json').read_text(encoding='utf8'))

@lru_cache(maxsize=1)
def decision():
    return json.loads((model.HERE/'decision_v3.json').read_text(encoding='utf8'))

def teacher_prob(o):
    w=weights()
    z=np.clip((model.inputs(o)-w['mean'])/w['scale'],-5,5)
    return softmax(z@np.array(w['coef']).T+w['bias'],axis=1)

def decode(prob,valid,start_level,levels,turn,threshold,duration,repeat):
    levels=np.unique(levels)
    idx=int(np.searchsorted(levels,start_level))
    if idx>=len(levels) or levels[idx]!=start_level:raise ValueError('Unknown starting floor')
    seq=np.empty(len(prob),float)
    p=smooth(prob,5)
    active=(np.maximum(p[:,0],p[:,2])>=threshold)&valid
    signal=np.where(active,np.where(p[:,2]>=p[:,0],1,-1),0)
    direction=age=quiet=0
    last=-1000
    phase=0
    yaw=0.
    for i,s in enumerate(signal):
        if not valid[i]:
            direction=age=quiet=phase=0
            yaw=0.
        elif not s:
            quiet+=1
            if quiet>12:direction=age=phase=0
        else:
            if direction!=s:
                direction=s
                age=phase=0
                yaw=0.
            quiet=0
            age+=1
            yaw+=turn[i]
            # First event is inferred at its midpoint. Repeats need fresh, full
            # support and optionally a new turn independent of the preceding flight.
            required=2*duration if phase else duration
            if age>=required and i-last>=24 and (not phase or abs(yaw)>=repeat):
                idx=max(0,min(len(levels)-1,idx+direction))
                last=i
                phase=1
                age=0
                yaw=0.
        seq[i]=levels[idx]
    return seq

def infer(raw,o,start,g,a,base_xy=None):
    if not len(o['t']):return np.array([],float)
    if np.isfinite(o['p'][0]):return guarded(o,g,start[3])[:,1]
    cfg=decision().copy()
    wt=cfg.pop('teacher_weight')
    wb=cfg.pop('tree_weight')
    p=(1-wt-wb)*model.linear_prob(o)
    if wt:p+=wt*teacher_prob(o)
    if wb:p+=wb*model.probabilities(model.inputs(o),model.network())
    return decode(p,o['valid'],start[3],g['levels'],o['turn'],**cfg)
