"""Observe the raw estimate and candidate without relaxing the display constraint."""
from collections import Counter
import numpy as np
from graph_walker import dev, beam, follow, match, motion
from bearing_axis.diagnose import classify, offsets
from .model import require, DT

def connected(paths,values,speed):
    t,_,h,ok,origin=values
    net=paths.net
    tracker=beam.Beam(net,origin)
    pose=paths.nearest(origin)
    raw=paths.position(*pose)
    target=raw
    available=True
    stages={key:np.full((len(t),2),np.nan) for key in ('prior','proposal','display')}
    stats=Counter(dict(changes=0,unlinked=0,lagOver5=0,fast=0))
    for i in range(len(t)):
        if not ok[i]:
            continue
        p0=paths.position(*pose)
        if speed[i]>0:
            raw=tracker.take(h[i],speed[i]*DT)
            e,u,_,_,cost=tracker.hyp
            xy=net.start[e]+net.unit[e]*u[:,None]
            goal=np.linalg.norm(xy-raw,axis=1).argmin()
            idx=goal
            if np.linalg.norm(p0-raw)>1.:
                idx=follow.alternative(paths,pose,goal,e,u,cost,'agree')
            target=xy[idx]
            pose,gap=paths.move(pose,(e[idx],u[idx]),.75)
            available=bool(np.isfinite(gap))
            if not available:
                stats['unlinked']+=1
            else:
                stats['changes']+=int(idx!=goal)
                stats['lagOver5']+=int(gap>5.)
        stages['prior'][i]=raw
        stages['proposal'][i]=target
        if available:
            p=paths.position(*pose)
            length=np.linalg.norm(p-p0)
            stats['fast']+=int(length>.750001)
            require(length<=.75001,'Display speed limit')
            stages['display'][i]=p
    return stages,dict(stats)

def details(t,stages,truth):
    errors={k:offsets((t,p),truth) for k,p in stages.items()}
    ix=dev.previous(t,truth.time)
    acc=Counter()
    distance=np.linalg.norm(errors['display'],axis=1)
    cases={r:Counter() for r in (3,5)}
    for i in np.flatnonzero(truth.use):
        clock=truth.time[i]-t[ix[i]] if ix[i]>=0 else np.inf
        valid=ix[i]>=0 and clock<DT+1.e-9 and np.isfinite(distance[i])
        group='early' if clock<.125 else 'late'
        if valid:
            acc[group]+=1
        else:
            acc['missing']+=1
        if not distance[i]<=5:
            if valid:
                acc[classify(truth,i,errors['display'][i])]+=1
                acc[group+'Failure']+=1
                # This is a kinematic bound, not a new estimated position.
                if distance[i]-3*max(clock,0)>5:
                    acc['beyondTickReach']+=1
        for r,c in cases.items():
            code=''.join(str(int(np.linalg.norm(errors[k][i])<=r)) for k in ('prior','proposal','display'))
            c[code]+=1
    return distance[truth.use],acc,cases

def measure(paths,values,speed,truth):
    stages,stats=connected(paths,values,speed)
    t=values[0]
    pred=(t,stages['display'])
    result=match.evaluate(pred,truth)
    result.pop('jump')
    result.update(motion.extra(pred,truth))
    result.update(stats)
    errors,causes,cases=details(t,stages,truth)
    require(result['hit5']==int(sum(errors<=5)),'Metric drift')
    return result,errors,causes,cases

def summarize(rows):
    totals={}
    bins={3:Counter(),5:Counter()}
    causes=Counter()
    for result,_,c,counts in rows:
        dev.add(totals,result)
        causes.update(c)
        for r,d in counts.items():
            bins[r].update(d)
    cross={}
    for r,table in bins.items():
        require(sum(table.values())==totals['marks'],'Omitted markers')
        get=lambda k: sum(v for s,v in table.items() if s[k]=='1')
        require(get(2)==totals['hit'+str(r)],'Output count mismatch')
        cross[str(r)]=dict(prior=get(0),proposal=get(1),display=get(2),
               proposalLost=sum(v for s,v in table.items() if s[1:]=='10'),
               displaySaved=sum(v for s,v in table.items() if s[1:]=='01'),
               cells={format(i,'03b'):table[format(i,'03b')] for i in range(8)})
    timing={k:causes[k] for k in ('early','late','earlyFailure','lateFailure','missing','beyondTickReach')}
    errors={k:causes[k] for k in ('ahead','behind','cross','unclear')}
    require(sum(errors.values())+timing['missing']==totals['marks']-totals['hit5'],'Mistakes')
    require(timing['early']+timing['late']+timing['missing']==totals['marks'],'Timing coverage')
    return dict(display=totals,stages=cross,clock=timing,errors=errors)
