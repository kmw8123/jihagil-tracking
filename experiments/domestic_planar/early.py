"""Attempt to identify a previously ambiguous flight from the first level bend.
No later pressure event or downstream connector is required.
"""
import numpy as np
from experiments.domestic_anchors.matching import dot,consensus
from .landmarks import project,TYPES
from .confirmed import Link,guarded

def support(plan,frame,trace):
    # Marginalise a small amount of landing, centreline and heading error.
    # Traces with large adjustments incur a prior cost. Mask gaps are weak
    # evidence, structural penetrations carry a separate, stronger penalty.
    u=frame.edge.axis
    shifts=np.array([x+1j*y for x in (-1.,0.,1.) for y in (-1.,0.,1.)])
    yaw=np.deg2rad(np.arange(-12,13,4))
    starts=frame.edge.b+shifts*u
    rays=(trace-trace[0])/frame.turn
    cloud=starts[:,None,None]+np.exp(1j*yaw)[None,:,None]*rays
    mids=.5*(cloud[:,:,1:]+cloud[:,:,:-1])
    xy=np.concatenate([cloud,mids],axis=-1)
    coverage=np.minimum(1.,plan.sample(xy)/.45).mean(axis=2)
    wall=(plan.sample(xy,True)>0).mean(axis=2)
    quality=coverage-2.*wall-.05*abs(shifts[:,None])**2-.08*(yaw[None,:]/np.deg2rad(12))**2
    return float(quality.max())

def candidates(s,events,history,plans):
    log=[]
    for turn,_ in events:
        if not turn.states:
            continue
        latest=next((row for row in reversed(history) if row["t"]*2<=turn.tick and
                     row["reason"]!="gate"),None)
        if latest is None or latest["reason"]!="ambiguous":
            continue
        event=s.events[int(latest["t"]*2)]
        if event.end!=turn.states[0].end or turn.bend-event.end<5:
            continue
        track=s.revised[:turn.bend+8]
        trace=track[event.end:]
        if abs(np.diff(trace)).sum()<5.:
            continue
        options=[]
        for state in turn.states:
            edge=state.edge
            if edge.dest not in plans:
                options=[]
                break
            plan=plans[edge.dest]
            score=support(plan,state,trace)-.05*state.cost
            proposed=project(plan,state,turn,track)
            kinds=tuple(sorted(p.kind for p in proposed))
            options.append((score,abs(edge.b-edge.a),kinds))
        if options:
            log.append((turn,event,options))
    return log

def early_links(s,cases,allowed):
    seen=set()
    for turn,event,options in cases:
        if event.end in seen:
            continue
        # Prefer a plausible shape. A missing alternative on an incomplete map
        # alone cannot prove the identity of a staircase or escalator.
        ranked=[(score,span,kinds) for score,span,kinds in options
                if set(kinds).intersection(allowed)]
        if not ranked:
            continue
        best=max(score for score,_,_ in ranked)
        if best<.65:
            continue
        survivors=[span for score,span,_ in ranked if score>=best-.15]
        length=consensus(survivors,1.5)
        if length is None or any(score>best+.10 and abs(span-length)>1.5
                                 for score,span,_ in options):
            continue
        measured=dot(s.revised[event.end]-s.revised[event.begin],event.axis)
        seen.add(event.end)
        verified=set().union(*(set(kinds) for score,span,kinds in ranked if score>=best-.15))
        yield Link(turn.tick,turn.bend,.5*np.clip(length-measured,-4.,4.)*event.axis,
                   tuple(sorted(verified.intersection(allowed))))

def variants(s,events,history,plans,baseline):
    cases=candidates(s,events,history,plans)
    methods={"early":TYPES,**{"early_"+k:(k,) for k in TYPES}}
    return {mode:guarded(baseline,[],early_links(s,cases,keys),s.events,keys,direct=False)
            for mode,keys in methods.items()}
