"""Walking turns from sensor odometry. No pose labels or map locations."""
from dataclasses import dataclass
import numpy as np
from experiments.domestic import motion
from experiments.domestic_anchors.matching import Start, match, edges

@dataclass(frozen=True)
class Turn:
    tick:int
    bend:int
    point:complex
    incoming:complex
    outgoing:complex
    angle:float
    states:tuple

def turns(s,station,start):
    """Clock is 2 Hz. Require displacement on BOTH sides plus local angle peak.
    Use r[t] only when it has been fully revised, 11 sensor ticks later.
    """
    catalog=list(edges(station))
    prev=[]
    last=-100
    p=s.revised
    # Each candidate uses a 5 s interval. Before selecting a peak, wait
    # for its two neighbours. All outputs remain on the receipt clock.
    history=[]
    for current in range(len(s.path)):
        if current in s.events:
            event=s.events[current]
            prev=[] if event is None else match(catalog,start,prev,event,p[:current+1-motion.LAG])
            start=Start()
        j=current-motion.LAG
        if j<14:
            continue
        k=j-5
        a=p[k-1]-p[k-5]
        b=p[k+5]-p[k+1]
        angle=float(np.angle(b*a.conjugate(),deg=True))
        peak=0.
        if min(abs(a),abs(b))>=1.1 and 32<=abs(angle)<=148:
            dx=np.diff(p[k-5:k+6])
            r1=abs(a)/max(1e-6,abs(dx[:4]).sum())
            r2=abs(b)/max(1e-6,abs(dx[-4:]).sum())
            if min(r1,r2)>=.86 and np.median(abs(s.slope[k-3:k+6]))<.15:
                peak=abs(angle)*r1*r2
        history.append((peak,k,a,b,angle))
        if len(history)<5:
            continue
        history=history[-5:]
        power,m,u,v,deg=history[2]
        if not power or m-last<7 or np.argmax([r[0] for r in history])!=2:
            continue
        last=m
        states=tuple(frame for frame in prev if frame.end<=m-2)
        yield Turn(current,m,p[m],u/abs(u),v/abs(v),deg,states)
