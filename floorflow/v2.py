"""Alternate decoder. Require another turning phase for each additional sustained flight."""
from functools import lru_cache
import json
import numpy as np
from . import model
from floors.model import smooth
from recovery.guard import guarded

def decode(prob,valid,start_level,levels,turn,threshold,seconds,rotation):
    levels=np.unique(levels)
    pos=int(np.searchsorted(levels,start_level))
    if pos>=len(levels) or levels[pos]!=start_level:raise ValueError('Unknown starting floor')
    seq=np.empty(len(prob),float)
    p=smooth(prob,5)
    yaw=np.r_[0.,np.cumsum(np.where(valid,turn,0.))]
    active=(np.maximum(p[:,0],p[:,2])>=threshold)&valid
    signal=np.where(active,np.where(p[:,2]>=p[:,0],1,-1),0)
    direction=quiet=age=0
    last=-1000
    begin=0
    last_invalid=0
    for i,s in enumerate(signal):
        if not valid[i]:
            direction=age=quiet=0
            last_invalid=i+1
        elif not s:
            quiet+=1
            if quiet>=10:direction=age=0
        else:
            if direction!=s:
                direction=s
                age=0
                begin=max(0,last+1,i-8,last_invalid)
            age+=1
            quiet=0
            if age>=2*seconds and i-last>=24:
                # Net turn of a still-valid stage. Previously consumed turns cannot be re-used.
                pivot=abs(yaw[i+1]-yaw[max(begin,i-40)])
                if pivot>=rotation:
                    pos=max(0,min(len(levels)-1,pos+direction))
                    last=i
                    age=0
                    begin=i+1
        seq[i]=levels[pos]
    return seq

@lru_cache(maxsize=1)
def decision():
    return json.loads((model.HERE/'decision_v2.json').read_text(encoding='utf8'))

def infer(raw,o,start,g,a,base_xy=None):
    if not len(o['t']):return np.array([],float)
    if np.isfinite(o['p'][0]):return guarded(o,g,start[3])[:,1]
    cfg=decision().copy()
    w=cfg.pop('tree_weight')
    p=model.probabilities(model.inputs(o),model.network()) if w>0 else 0.
    if w<1:p=w*p+(1-w)*model.linear_prob(o)
    return decode(p,o['valid'],start[3],g['levels'],o['turn'],**cfg)
