"""Detect a usable approach and a settled endpoint from past/current observations."""
from collections import Counter
from math import isfinite, log

import numpy as np


def approach(points, centre):
    """Prior samples on the source level. A lone hit is insufficient."""
    distance=[abs(p-centre) for p in points]
    near=[i for i,v in enumerate(distance) if v<=5]
    if not near or len(points)-near[-1]>5:
        return False
    # Require two consecutive in-radius observations during this approach.
    return any(d<=5 and distance[i-1]<=5 and
               (min(d,distance[i-1])<=2.5 or distance[0]-min(d,distance[i-1])>=.5)
               for i,d in enumerate(distance) if i>0)


def pending_update(history,anchors,new,i):
    old=history[-1][0]
    if abs(new-old)!=1:
        return None,'nonadjacent'
    candidates=[anchors[new][k] for k,centre in anchors.get(old,{}).items()
                if k in anchors.get(new,{}) and approach([s[1] for s in history],centre)]
    if not candidates:
        return None,'approach_absent'
    direction=1 if new>old else -1
    reference=min(direction*s[2] for s in history)
    return (i,new,direction,reference,candidates),None


def schedule(track,pressure,anchors):
    """One decision at most per pressure transition. No retroactive output."""
    if len(pressure)!=len(track)+1:
        raise ValueError('Pressure clock')
    pending=None
    approvals={}
    history=[]
    previous=None
    audit=Counter()
    delay_ticks=[]
    for i,row in enumerate(track):
        good=np.isfinite(row).all()
        fl=int(row[2]) if good else None
        p=pressure[i+1]
        if pending and (not good or not isfinite(p) or p<=0 or fl!=pending[1]):
            audit['interrupted']+=1
            pending=None
        if fl!=previous:
            if previous is not None and good:
                audit['changed']+=1
                if history and isfinite(p) and p>0:
                    pending,reason=pending_update(history,anchors,fl,i)
                    if reason:
                        audit[reason]+=1
                else:
                    audit['no_pressure']+=1
            history=[]
        previous=fl
        if not good or not isfinite(p) or p<=0:
            history=[]
            continue
        h=-8434.5*log(p/1000.)
        history.append((fl,complex(*row[:2]),h))
        history=history[-16:]
        if pending is None:
            continue
        started,level,sign,reference,candidates=pending
        recent=[s[2] for s in history[-3:]]
        if len(recent)==3 and max(recent)-min(recent)<=.35 and abs(h-recent[0])<=.12 and (
                sign*h-reference>=1.5):
            approvals[i]=candidates
            delay_ticks.append(i-started)
            audit['approved']+=1
            pending=None
        elif i-started>=24:
            audit['timeout']+=1
            pending=None
    if pending is not None:
        audit['unfinished']+=1
    assert sum(audit.values())==2*audit['changed']
    return approvals,audit,delay_ticks
