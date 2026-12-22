"""Admit an early floor only in the first, unfinished phase of a V3 event."""
import numpy as np
from floorflow.v3 import decision
from .model import admissible, apply, evidence, predict


def pending(p, valid, level):
    # Same signal, threshold, tolerated silence and first-event duration as V3.
    # Prevent double consumption of recent samples across an already spent flight.
    cfg = decision()
    if cfg['tree_weight'] or cfg['teacher_weight'] != .2:
        raise ValueError('Baseline changed')
    on = (np.maximum(p[:,0],p[:,2]) >= cfg['threshold']) & valid
    raw = np.where(on,np.where(p[:,2] >= p[:,0],1,-1),0)
    direction = count = quiet = 0
    out = np.zeros(len(raw),int)
    for i,s in enumerate(raw):
        if not valid[i]:
            direction = count = quiet = 0
            continue
        if s:
            if s != direction:
                direction,count = s,0
            quiet = 0
            count += 1
        else:
            quiet += 1
            if quiet > 12:
                direction = count = 0
        # A change in the displayed floor can also reflect a radio correction.
        if i and level[i] != level[i-1] and direction:
            count = cfg['duration']
        if 0 < count < cfg['duration']:
            out[i] = direction
    return out


def phase(level,o,x,configs):
    data,p,valid = evidence(o,level,x)
    waiting = pending(p,valid,level)
    outputs = {}
    for key,(w,policy) in configs.items():
        if not policy[1]:
            outputs[key] = level.copy()
            continue
        score = predict(data[key],w)
        direction,conf = admissible(level,p,valid,score)
        allowed = np.where(waiting == direction,direction,0)
        proposal = apply(level,(allowed,conf),valid & (waiting != 0),policy)
        outputs[key] = np.where((waiting != 0) & (proposal == level+waiting),proposal,level)
    return outputs
