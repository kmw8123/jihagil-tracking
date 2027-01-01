"""Post-filter for a camera-free domestic pedestrian tracker. No AR fields in this API."""
from dataclasses import dataclass
import numpy as np
from experiments.domestic import motion, drift, engine, radio
from .events import passages, DelayedBelt
from .matching import Start, edges, gate_lines, match, consensus, dot, gate_displacement

@dataclass
class Sensors:
    path:np.ndarray
    revised:np.ndarray
    activity:np.ndarray
    slope:np.ndarray
    events:dict

def prepare(model,x,ios,baro,fixes):
    info={}
    p=model.from_features(x,ios,escalator=DelayedBelt(),diagnostics=info)
    t=np.arange(len(p))*.5
    q=p if fixes is None else radio.pace(p,t,fixes)[0]
    heading=drift.apply(x,model.rates[int(ios)],"head")["head"]
    decisions=dict(passages(baro,x["now"],heading))
    # Keep the same OS correction as the control. Read a revised point
    # ONLY from tick + LAG onwards, even during offline replay.
    return Sensors(q,info["retimed"]+(q-p),x["now"][:,0],x["slope"],decisions)

def correction(s,station,start=Start(),mode="guard_gate"):
    """2 Hz causal replay. Offsets take effect only after a landmark is recognised."""
    if mode not in ("full_span","span","sequence","gates","combined","fraction","stairs","escalators",
                    "register","guard","relative_gate","guard_gate"):
        raise ValueError(mode)
    path=s.path.copy()
    log=[]
    if not station:
        return path,log
    choices=list(edges(station))
    lines=gate_lines(station)
    offset=goal=0j
    states=[]
    lastgate=-1000
    last_offset=0j
    for tick in range(len(path)):
        j=tick-motion.LAG
        revised=s.revised[:max(0,j+1)]
        if tick in s.events:
            event=s.events[tick]
            old=states
            states=[] if event is None else match(choices,start,old,event,revised)
            # Missed association: a new map frame needs fresh evidence.
            # Do not bind a later flight to the original departure floor.
            start=Start()
            row=dict(t=tick/2,n=len(states),shift=0.,reason="unmatched")
            log.append(row)
            if event is not None:
                row.update(begin=event.begin/2,end=event.end/2,dz=event.dz,quiet=event.quiet)
            if states:
                axis=event.axis
                measured=dot(revised[event.end]-revised[event.begin],axis)
                lengths=[abs(m.edge.b-m.edge.a) for m in states]
                kinds=sorted({m.edge.kind for m in states})
                row.update(candidates=[m.edge.key for m in states],kinds=kinds,
                           distance=measured,span=[min(lengths),max(lengths)])
                span=consensus(lengths,1.5)
                reason="span"
                change=None
                if span is not None:
                    target=span
                    if mode=="fraction":
                        target=np.median([abs(m.edge.b-m.edge.a)*min(1.,abs(event.dz/m.edge.height))
                                          for m in states])
                    change=target-measured
                if old and mode in ("sequence","combined","guard","register","guard_gate"):
                    # Use inter-landmark displacement only when *all* surviving
                    # associations agree. Restrict shifts to the travel axis.
                    residuals=[dot((m.edge.b-o.edge.b)*o.turn-(revised[event.end]-revised[o.end])
                                    +last_offset-goal,axis) for o in old for m in states]
                    delta=consensus(residuals,1.5)
                    if delta is not None and abs(delta)<5.:
                        change=delta
                        reason="sequence"
                if change is None:
                    row["reason"]="ambiguous"
                elif mode=="register" and reason!="sequence":
                    row["reason"]="registration_only"
                elif (mode in ("guard","guard_gate") and reason=="span" and kinds==["escalator"]
                      and event.quiet>=.8 and
                      abs(.5*(event.end-event.begin)*DelayedBelt().horizontal-measured)<=max(1.,measured*.15)
                      and abs(abs(event.dz)*np.sqrt(3.)-measured)<=max(1.,measured*.15)):
                    # On a quiet flight the pressure change and nominal speed
                    # corroborate the travelled distance. Its full mesh can
                    # include flat treads or sections outside the recording.
                    row["reason"]="motor_agreement"
                elif (mode in ("gates","relative_gate") or (mode=="stairs" and kinds!=["stairs"]) or
                      (mode=="escalators" and kinds!=["escalator"])):
                    row["reason"]="control"
                else:
                    # Unsurveyed meshes and pressure endpoints have finite
                    # resolution. Reject large jumps; compare a hard snap too.
                    step=float(change if mode=="full_span" else .5*np.clip(change,-4,4))
                    goal+=step*axis
                    row.update(shift=step,reason=reason)
            last_offset=goal
        elif states and lines and mode in ("combined","gates","register","guard","guard_gate","relative_gate") and j-lastgate>=20 and j>=10 and abs(s.slope[j])<.10:
            relative=mode in ("relative_gate","guard_gate")
            for test in ([False,True] if relative else [False]):
                proposals=[gate_displacement(state,lines,revised,s.activity,j,test) for state in states]
                if (all(p is not None for p in proposals) and
                        max(abs(z-proposals[0]) for z in proposals)<(1.5 if test else .5)):
                    step=.5*np.mean(proposals)
                    log.append(dict(t=tick/2,n=len(states),reason="gate",shift=float(abs(step)),
                                    signal="pace" if test else "pause"))
                    goal+=step
                    lastgate=j
                    break
        # Smooth over successive ticks. Do not rewrite an earlier output.
        offset+=(goal-offset)*min(1.,.35/max(1e-10,abs(goal-offset)))
        path[tick]+=offset
    return path,log

def estimate(model,acc,gyro,baro,t,ios,station,start=Start(),*,fixes=None,register_at=2.,mode="guard_gate"):
    x=engine.front(acc,gyro,baro,t,register_at)
    return correction(prepare(model,x,ios,baro,fixes),station,start,mode)
