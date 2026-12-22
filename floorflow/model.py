"""Streaming floor-event model. An increment is always one adjacent level."""
from pathlib import Path
from functools import lru_cache
import json,numpy as np
from scipy.special import softmax
from floors.model import smooth,features as linear_features,score as linear_score
from recovery.guard import guarded

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def inputs(o):
    # Only 86 accelerometer and gyroscope channels. Ignore pressure, yaw sign and IDs.
    q=np.asarray(o['X'],float)[:,:86]
    turn=np.abs(o['turn'])[:,None]
    keep=[i for i in range(43,86) if i not in (47,)]
    v=np.column_stack([q[:,keep],turn])
    mean=smooth(v,8)
    spread=np.sqrt(np.maximum(0.,smooth(v*v,8)-mean**2))
    return np.column_stack([mean,spread,smooth(v,16),smooth(v[:,:21],24)])

def probabilities(X,network):
    # Numeric trees only, no deserialization of estimator objects.
    raw=np.tile(network['base'],(len(X),1))
    for klass,nodes in enumerate(network['trees']):
        for tree in nodes:
            a=np.asarray(tree,dtype=float)
            j=np.zeros(len(X),dtype=int)
            for _ in range(len(tree)):
                idx=np.flatnonzero(a[j,0]>=0)
                if not len(idx):break
                key=j[idx]
                left=X[idx,a[key,0].astype(int)]<=a[key,1]
                j[idx]=np.where(left,a[key,2],a[key,3]).astype(int)
            else:raise ValueError('Malformed tree')
            raw[:,klass]+=a[j,4]
    return softmax(raw,axis=1)

@lru_cache(maxsize=1)
def baseline():
    return json.loads((ROOT/'floors/linear_2022.json').read_text(encoding='utf8'))

def linear_prob(o):return linear_score(linear_features(o),baseline())


@lru_cache(maxsize=1)
def network():
    return json.loads((HERE/'trees.json').read_text(encoding='utf8'))

@lru_cache(maxsize=1)
def decision():
    return json.loads((HERE/'decision.json').read_text(encoding='utf8'))

def decode(prob,valid,start_level,levels,threshold,seconds):
    """2 Hz. Track a single episode up to a stable return to level walking."""
    levels=np.unique(levels)
    level=int(np.searchsorted(levels,start_level))
    if level>=len(levels) or levels[level]!=start_level:raise ValueError('Unknown starting floor')
    p=smooth(prob,5)
    act=(np.maximum(p[:,0],p[:,2])>=threshold)&(abs(p[:,0]-p[:,2])>=.15)
    signal=np.where(valid&act,np.where(p[:,2]>=p[:,0],1,-1),0)
    seq=np.empty(len(p),float)
    direction=age=quiet=0
    last=-100
    locked=False
    for i,s in enumerate(signal):
        if not valid[i]:
            # Missing sensors do not constitute a new departure.
            direction=age=quiet=0
        elif s==0:
            quiet+=1
            if quiet>=5:
                direction=age=0
                locked=False
        elif locked:
            quiet=0
        else:
            quiet=0
            if direction!=s:
                direction=s
                age=0
            age+=1
            if age>=int(seconds*2) and i-last>=24:
                level=max(0,min(len(levels)-1,level+direction))
                locked=True
                last=i
        seq[i]=levels[level]
    return seq

def infer(raw,o,start,g,a,base_xy=None):
    """Only start level, map levels, accelerometer/gyro and pressure availability used."""
    if not len(o['t']):return np.array([],float)
    if np.isfinite(o['p'][0]):return guarded(o,g,start[3])[:,1]
    cfg=decision().copy()
    w=cfg.pop('tree_weight')
    p=probabilities(inputs(o),network()) if w>0 else 0.
    if w<1:p=w*p+(1-w)*linear_prob(o)
    return decode(p,o['valid'],start[3],g['levels'],**cfg)
