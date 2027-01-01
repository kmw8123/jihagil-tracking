"""Second experiment. Verify a bend before using it for a location update."""
from dataclasses import dataclass
import numpy as np
from experiments.domestic_anchors.matching import match,Start,consensus,dot,edges
from experiments.domestic import motion
from .landmarks import project,TYPES

@dataclass(frozen=True)
class Link:
    tick:int
    bend:int
    displacement:complex
    kinds:tuple

def delayed(s,events,history,all_edges,start):
    """An ambiguous first flight may be resolved after a second one.
    Keep this control separate from any effect of the intervening bends.
    """
    states=[]
    for r in history:
        if r["reason"]=="gate":
            continue
        t=int(r["t"]*2)
        f=s.events[t]
        states=[] if f is None else match(all_edges,start,states,f,s.revised[:t+1-motion.LAG])
        start=Start()
        if r["reason"]!="ambiguous":
            continue
        # Find the next alarm in receipt order. No updates are issued unless
        # BOTH flights and their geometry are available at the decision tick.
        following=next((i for i in s.events if i>t),None)
        if following is None or s.events[following] is None:
            continue
        g=s.events[following]
        if g.begin<=f.end:
            continue
        pair=[turn for turn,_ in events if turn.tick<=following and f.end<turn.bend<g.begin
              and turn.states and turn.states[0].end==f.end]
        nxt=next((v for v in history if v["t"]==following/2 and v.get("candidates")),None)
        if not nxt:
            continue
        prefix=s.revised[:following-motion.LAG+1]
        yield following,f,g,pair,states,nxt,prefix

def links(s,station,plans,events,history,start):
    all_edges=list(edges(station))
    for tick,f,g,bends,old,nxt,prefix in delayed(s,events,history,all_edges,start):
        eligible=[e for e in all_edges if e.key in nxt["candidates"]]
        lengths=[]
        kinds=set()
        for state in old:
            if not match(eligible,Start(),[state],g,prefix):
                continue
            lengths.append(abs(state.edge.b-state.edge.a))
            level=plans.get(state.edge.dest)
            if level is not None:
                for turn in bends:
                    kinds.update(p.kind for p in project(level,state,turn,prefix))
        span=consensus(lengths,1.5)
        if span is None:
            continue
        delta=span-dot(prefix[f.end]-prefix[f.begin],f.axis)
        yield Link(tick,bends[-1].bend if bends else -1,.5*np.clip(delta,-4.,4.)*f.axis,tuple(sorted(kinds)))

def conflict(s,t,plans):
    """Map clearances are not observations. Require a contradictory local path
    in a majority of candidate frames, not merely a nearby alternative."""
    n=0
    for fr in t.states:
        p=plans.get(fr.edge.dest)
        if p is None:
            continue
        a=s.revised[max(fr.end,t.bend-4):t.bend+6]
        trace=fr.edge.b+(a-s.revised[fr.end])/fr.turn
        if np.count_nonzero(p.sample(trace)<.15)>=3 or p.sample(trace,True).any():
            n+=1
    return n*2>len(t.states)

def checked_events(s,events,plans):
    for t,options in events:
        if options and conflict(s,t,plans):
            yield t,options

def guarded(baseline,events,links,alarms,allowed=TYPES,*,direct=True,recover=True,unconditional=False):
    """Two offsets. Confirmed links persist. A low-confidence local correction
    is confined to the neighbourhood of the bend and fades as the user leaves.
    """
    times={t.tick:(t,h) for t,h in events}
    by_time={l.tick:l for l in links}
    out=baseline.copy()
    log=[]
    permanent=local=shown=0j
    last=-1000
    for i in range(len(out)):
        if i in alarms:
            local=0j
        if i in by_time and recover:
            link=by_time[i]
            if unconditional or set(link.kinds).intersection(allowed):
                permanent+=link.displacement
                log.append(dict(at=i*.5,bend=None if unconditional else link.bend*.5,
                                kind="relinked",step=float(abs(link.displacement)),
                                confirmed_by=[] if unconditional else list(link.kinds)))
        if direct and i in times:
            t,h=times[i]
            choices=[z for z in h if z.kind in allowed]
            if choices and all(z.frames*2>=len(t.states) for z in choices):
                # Only adjust progress along the approach. The width of an
                # outgoing aisle is not evidence of new forward travel.
                offsets=[dot(z.delta,t.incoming) for z in choices]
                adjustment=consensus(offsets,1.5)
                if adjustment is not None and abs(adjustment)>.35:
                    local=t.incoming*np.clip(.5*adjustment,-1.25,1.25)
                    last=i
                    log.append(dict(at=i*.5,bend=t.bend*.5,kind="+".join(z.kind for z in choices),
                                    step=float(abs(local))))
        reach=1. if i-last<12 else max(0.,1.-(i-last-12)/16.)
        target=permanent+local*reach
        shown+=(target-shown)*min(1.,.30/max(1.e-6,abs(target-shown)))
        out[i]+=shown
    return out,log

def alternatives(s,station,plans,baseline,events,history,start):
    known=list(links(s,station,plans,events,history,start))
    filtered=list(checked_events(s,events,plans))
    args=(baseline,filtered,known,s.events)
    out={"relink_only":guarded(*args,direct=False,unconditional=True),
         "validated":guarded(*args,direct=False),
         "local":guarded(*args,recover=False),"confirmed":guarded(*args)}
    for kind in TYPES:
        out["local_"+kind]=guarded(*args,(kind,),recover=False)
        out["confirmed_"+kind]=guarded(*args,(kind,))
        out["validated_"+kind]=guarded(*args,(kind,),direct=False)
    return out
