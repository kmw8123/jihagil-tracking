"""Counterfactual changes on the shadow graph with no interpolated reference."""
from collections import Counter
import numpy as np
from graph_walker.dev import previous
from graph_walker.pace import wrap
from horizon_policy import policy as hp
from corridor_consensus.rank import loss
from map_filter.evaluate import require


def same(a,b):
    return a[0]==b[0] and a[1]==b[1]


def one(paths,record,yaw,speed,first,final,alternative):
    frames,base,_=record
    start=first+1-hp.H
    state=base[start]
    active=True
    queue=hp.rollout(paths,alternative,yaw[start],speed[start])
    timeline={}
    joined=None
    for j in range(start,final+1):
        q=frames[j]
        offset=j-start
        active=active and offset<hp.H and hp.compatible(q,yaw[j],yaw[start])
        if q.valid and q.moving:
            state=hp.move(paths,state,queue[offset] if active else q.base)
        if j>=first:
            timeline[j]=state
            if same(state,base[j+1]):
                joined=j-first
                break
    return timeline,joined


def bends(points):
    v=np.diff(points,axis=0)
    phi=np.arctan2(v[:,1],v[:,0])
    good=np.linalg.norm(v,axis=1)>.05
    return np.r_[False,False,good[1:]&good[:-1]&(np.abs(wrap(np.diff(phi)))>=np.pi/4)][:len(points)]


def delayed(paths,record,values,speed,y,totals):
    frames,base,features=record
    t,_,yaw,valid,_=values
    marks=np.flatnonzero(y.use)
    tick=previous(t,y.time)
    turn=bends(y.points)
    pairs=[]
    for m,k in enumerate(marks):
        first=int(tick[k])
        i=first-hp.H+1
        if i<0 or y.time[k]-t[first]>=.25+1.e-9 or not valid[i:first+1].all() or not frames[i].rivals:
            continue
        ix=marks[m:m+3]
        j=tick[ix]
        count=len(frames[i].rivals)
        if len(ix)<3:
            totals.update(tailMarks=1,tailOptions=count)
            continue
        if not valid[i:j[-1]+1].all() or np.any(y.time[ix]-t[j]>=.25+1.e-9):
            totals.update(incompleteMarks=1,incompleteOptions=count)
            continue
        # Two physically distinct labels can share the same 250 ms display.
        # Do not reward that decision twice in the future training objective.
        if not np.all(np.diff(j)>0):
            totals.update(incompleteMarks=1,incompleteOptions=count,sharedClockMarks=1)
            continue
        initial=np.stack([paths.position(*base[tick_no+1]) for tick_no in j])
        distances=np.linalg.norm(initial-y.points[ix],axis=1)
        corrections=[]
        for rival in frames[i].rivals:
            trace,joined=one(paths,record,yaw,speed,first,int(j[-1]),rival)
            after=np.stack([paths.position(*trace.get(at,base[at+1])) for at in j])
            corrections.append(np.linalg.norm(after-y.points[ix],axis=1))
            if joined is None:
                totals.update(censored=1)
            elif joined==0:
                totals.update(atFirst=1)
            else:
                totals.update(later=1,joinTicks=joined)
        result=np.array(corrections)
        advantage=loss(distances)[None,:]-loss(result)
        immediate=advantage[:,0]>1.e-9
        harms=(distances<=5)&(result>5)
        recovers=(distances>5)&(result<=5)
        late=harms[:,1:].any(1)
        rotated=bool(turn[ix[1:]].any())
        totals.update(marks=1,options=count,earlyBenefit=int(immediate.sum()),
                      earlyBetterLateLoss=int((immediate&late).sum()),laterLoss=int(late.sum()),
                      laterGain=int(recovers[:,1:].any(1).sum()),
                      lossOnlyLater=int((late&~harms[:,0]).sum()),afterTurn=int(rotated)*count,
                      turnWithLoss=int(rotated)*int(late.sum()),
                      noTurnWithLoss=int(not rotated)*int(late.sum()),
                      benefitReversed=int((immediate&((advantage@np.array([.5,.3,.2]))<0)).sum()))
        pairs.append((features[i],advantage))
    return pairs
