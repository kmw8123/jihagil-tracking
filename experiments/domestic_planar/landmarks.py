"""Causal proposals from surveyed or app geometry. No route or reference path."""
from dataclasses import dataclass
import numpy as np
from .turns import turns
from experiments.domestic_anchors.matching import Start
from experiments.domestic_anchors.anchor import prepare, correction
from experiments.domestic import engine

TYPES=("turn","junction","wall")
@dataclass(frozen=True)
class Pick:
    kind:str
    delta:complex
    support:float
    cost:float
    frames:int

def project(plan,state,turn,track):
    """Register the measured bend to a nearby passable elbow on this floor."""
    u,v=turn.incoming/state.turn,turn.outgoing/state.turn
    end=state.end
    k=turn.bend
    before=track[max(end,k-10):k+1]
    after=track[k:k+6]
    pos=state.edge.b+(turn.point-track[end])/state.turn
    # Local hypotheses along/across the approach. The user may cut the
    # inside corner; use the observed polyline for collision checks.
    delta=(np.arange(-4.,4.01,.4)[:,None]+1j*np.arange(-2.4,2.41,.4)).ravel()*u
    world=pos+delta
    body=np.r_[before,after[1:]]-turn.point
    interior=world[:,None]+body[None,:]/state.turn
    mids=(interior[:,1:]+interior[:,:-1])*.5
    trace=np.c_[interior,mids]
    support=plan.sample(trace)
    ok=((support>=.15).mean(axis=1)>=.82)&(plan.sample(world)>=.40)
    ok &= ~np.any(plan.sample(trace,True)>0,axis=1)
    if not ok.any():
        return []
    world,delta,support=world[ok],delta[ok],support[ok]
    # Forward motion after a turn must exist in the map. A wide open room
    # with no change in reachability is an uninformative turn.
    r=np.arange(.35,4.3,.25)
    arms=plan.sample(world[:,None,None]+np.array([-u,v])[None,:,None]*r)
    row_open=(arms>=.2).mean(axis=2)
    ok=(row_open.min(axis=1)>=.70)
    if not ok.any():
        return []
    world,delta,support=world[ok],delta[ok],support[ok]
    arms=arms[ok]
    extended=plan.sample(world[:,None,None]+np.array([u,-v])[None,:,None]*r)
    blocked=(extended<.20).sum(axis=2)
    confined=(blocked>=3).any(axis=1)
    # A clearance prior helps distinguish the axis of a passage from its
    # edge, but saturates so open halls do not attract the estimator.
    scores=(np.minimum(arms,1.6).mean(axis=(1,2))*.65+
            np.minimum(support,1.4).mean(axis=1)*.6-
            (support<.18).mean(axis=1)*2.-.045*abs(delta)**2)
    wall=plan.wall_distance(world,u)
    junction=plan.branches(world,u,v)
    outputs=[]
    def propose(kind,valid,utility):
        if not valid.any():
            return
        top=utility[valid].max()
        eligible=(utility>=top-.36)&valid
        if top<-.35:
            return
        weights=np.exp((utility[eligible]-top)*5.)
        q=delta[eligible]*state.turn
        center=np.average(q,weights=weights)
        spread=np.sqrt(np.average(abs(q-center)**2,weights=weights))
        if spread>1.75:
            return
        outputs.append(Pick(kind,complex(center),float(top),state.cost,1))
    propose("turn",confined,scores)
    propose("junction",junction,scores)
    # A physical wall ahead with a traversable observed turn. Exclude walking
    # parallel to a wall. Only use positive mesh evidence, never the mask edge.
    valid=(wall>=.5)&(wall<=3.5)&(abs(turn.angle)>=45)
    propose("wall",valid,scores-.18*(wall-1.4)**2)
    return outputs

def agree(items,n):
    """Reject contradictory offsets and weak minority hypotheses."""
    if not items or len(items)*2<n:
        return None
    ordered=sorted(items,key=lambda z:z.cost-z.support)
    best=ordered[0]
    close=[m for m in ordered if m.cost-m.support<=best.cost-best.support+1.6]
    if max(abs(m.delta-best.delta) for m in close)>1.75:
        return None
    mean=sum(r.delta for r in close)/len(close)
    return Pick(best.kind,mean,best.support,best.cost,len(close))

def evidence(s,station,plans,start):
    for turn in turns(s,station,start):
        items={key:[] for key in TYPES}
        for state in turn.states:
            floor=state.edge.dest
            if floor in plans:
                for proposal in project(plans[floor],state,turn,s.revised[:turn.bend+8]):
                    items[proposal.kind].append(proposal)
        hits=[v for vv in items.values() if (v:=agree(vv,len(turn.states))) is not None]
        yield turn,hits

def apply(baseline,events,allowed=TYPES):
    """The same bend can be recognised by several tests. Apply at most once.
    Offsets are absolute within each local map registration, never stacked
    for repeated observations of the same turn.
    """
    out=baseline.copy()
    target=shown=0j
    start=0j
    last=-1
    log=[]
    times={t.tick:(t,h) for t,h in events}
    for tick in range(len(out)):
        if tick in times:
            t,h=times[tick]
            options=[p for p in h if p.kind in allowed]
            if options:
                # Prefer the most constrained geometry; do not average
                # conflicting signs or count an elbow twice.
                p=max(options,key=lambda x:TYPES.index(x.kind))
                if max(abs(z.delta-p.delta) for z in options)<=1.75:
                    frame=t.states[0].end
                    if last!=frame:
                        start=target
                        last=frame
                    aim=start+p.delta*min(.5,1.8/max(abs(p.delta),1.e-6))
                    if abs(aim-target)>=.12:
                        log.append(dict(at=tick/2,bend=t.bend/2,angle=round(t.angle,1),
                                  kind=p.kind,step=float(abs(aim-target)),frames=p.frames,
                                  dx=float((aim-target).real),dy=float((aim-target).imag)))
                        target=aim
        shown+=(target-shown)*min(1.,.30/max(1.e-6,abs(target-shown)))
        out[tick]+=shown
    return out,log

def replay(s,station,plans,start):
    from .confirmed import alternatives
    baseline,history=correction(s,station,start)
    events=list(evidence(s,station,plans,start))
    variants={key:apply(baseline,events,(key,)) for key in TYPES}
    variants["combined"]=apply(baseline,events)
    variants["baseline"]=(baseline,[])
    variants.update(alternatives(s,station,plans,baseline,events,history,start))
    from .early import variants as early_variants
    variants.update(early_variants(s,events,history,plans,baseline))
    return variants,events

def estimate(model,acc,gyro,baro,t,ios,station,plans,start=Start(),*,fixes=None,register_at=2.,mode="validated"):
    x=engine.front(acc,gyro,baro,t,register_at)
    s=prepare(model,x,ios,baro,fixes)
    if mode in ("validated","relink_only"):
        from .confirmed import links,guarded
        path,history=correction(s,station,start)
        observations=[] if mode=="relink_only" else [(t,[]) for t in turns(s,station,start)]
        matches=links(s,station,plans,observations,history,start)
        return guarded(path,[],matches,s.events,direct=False,unconditional=mode=="relink_only")
    return replay(s,station,plans,start)[0][mode]
