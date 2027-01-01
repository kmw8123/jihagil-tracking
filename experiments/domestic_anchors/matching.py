"""Register sensor-frame tracks to Y-up map features, without a chosen route."""
from dataclasses import dataclass
import numpy as np

def dot(a,b):
    return (a*b.conjugate()).real

def xy(v):
    return complex(v[0],-v[2])

@dataclass(frozen=True)
class Start:
    floor:str|None=None
    group:str|None=None  # only if at that facility (e.g. selected street exit)

@dataclass(frozen=True)
class Edge:
    key:str
    kind:str
    group:str
    floor:str
    dest:str
    a:complex
    b:complex
    elevation:float
    height:float
    @property
    def axis(self):
        return (self.b-self.a)/abs(self.b-self.a)

@dataclass
class Frame:
    edge:Edge
    end:int
    turn:complex   # multiply a map vector by this to express it in the phone frame
    cost:float

def edges(station):
    for field,kind in (("stairs","stairs"),("escalators","escalator"),("meshEscalators","escalator")):
        for j,r in enumerate(station.get(field,[])):
            a,b=r["a"],r["b"]
            f,g=r.get("fromFloor"),r.get("toFloor")
            if not f or not g or abs(a[1]-b[1])<1.7 or abs(xy(a)-xy(b))<1.5:
                continue
            for lo,hi,u,v in ((a,b,f,g),(b,a,g,f)):
                dz=hi[1]-lo[1]
                op=r.get("operation")
                if (op=="up" and dz<0) or (op=="down" and dz>0):
                    continue
                if op in ("closed","unavailable","stopped"):
                    continue
                yield Edge(f"{field}/{j}",kind,r.get("group",""),u,v,
                           xy(lo),xy(hi),lo[1],dz)

def gate_lines(station):
    lines=list(station.get("gates",[]))
    if station.get("transfer"):
        lines.append(station["transfer"])
    return [(g["floor"],xy(g["a"]),xy(g["b"])) for g in lines
            if g.get("floor") and abs(xy(g["a"])-xy(g["b"]))>.3]

def match(choices,start,prev,event,track):
    """Keep all plausible matches. Only a consensus is allowed to move the estimate."""
    i,j=event.begin,event.end
    dist=dot(track[j]-track[i],event.axis)
    if event.straight<.9 or dist<2 or dist<.72*sum(abs(np.diff(track[i:j+1]))):
        return []
    states=[]
    for edge in choices:
        run=abs(edge.b-edge.a)
        dz=abs(edge.height)
        if edge.height*event.dz<=0 or abs(abs(event.dz)-dz)>max(1.6,.5*dz):
            continue
        if not (.53*run<=dist<=1.65*run):
            continue
        if event.quiet>.55 and edge.kind!="escalator":
            continue
        # An actively walking user can also be on an escalator.
        penalty=.5 if event.quiet<.2 and edge.kind=="escalator" else 0.
        cost=penalty+((dist-run)/max(1.4,.24*run))**2+((abs(event.dz)-dz)/max(1.,.25*dz))**2
        rot=event.axis/edge.axis
        if not prev:
            if start.floor and edge.floor!=start.floor:
                continue
            if start.group and edge.group!=start.group:
                continue
            states.append(Frame(edge,j,rot,cost))
            continue
        for state in prev:
            pe=state.edge
            if state.end>i or edge.floor!=pe.dest or abs(edge.elevation-(pe.elevation+pe.height))>1.8:
                continue
            delta=track[i]-track[state.end]
            expected=(edge.a-pe.b)*state.turn
            distance=sum(abs(np.diff(track[state.end:i+1])))
            err=abs(delta-expected)
            if abs(expected)>1.5*distance+3 or err>max(6,.42*distance) or dot(rot,state.turn)<.84:
                continue
            loss=(err/max(2,.20*distance))**2+(abs(rot-state.turn)/.24)**2
            angle=.65*state.turn+.35*rot
            states.append(Frame(edge,j,angle/abs(angle),.5*state.cost+cost+loss))
    if not states:
        return []
    best={}
    for s in sorted(states,key=lambda s:s.cost):
        if best and s.cost>next(iter(best.values())).cost+2.5:
            break
        best.setdefault((s.edge.key,s.edge.floor,s.edge.height>0),s)
    primary=next(iter(best.values())).cost
    return [Frame(s.edge,s.end,s.turn,s.cost-primary) for s in best.values() if s.cost<=primary+2.5]

def consensus(values,tolerance):
    if not values or np.ptp(values)>tolerance:
        return None
    return float(np.median(values))

def gate_displacement(state,lines,track,activity,tick,relative=False):
    """A physical line alone cannot independently tell when a gate was crossed.
    Require an observed slowdown then resumption, and passage through a finite
    segment roughly perpendicular to it. Only the normal component is observable.
    """
    j=tick
    lag=9 if relative else 5
    if j-state.end<2*lag:
        return None
    k=j-lag
    if relative:
        # Contrast with the walker's own speed, not the phone's acceleration
        # amplitude. An isolated gyro turn or an uninterrupted crossing is
        # insufficient. Compare entry and exit over four half-second strides.
        speed=2*abs(np.diff(track[k-lag:k+lag+1]))
        trough=np.convolve(speed,[1/3]*3,mode="valid")
        if (min(speed[:4].mean(),speed[-4:].mean())<.75 or
            trough[lag-2]>.90*min(speed[:4].mean(),speed[-4:].mean()) or
            np.argmin(trough)!=lag-2):
            return None
    elif not (np.mean(activity[k-4:k])>1.0 and activity[k]<.85
              and activity[k]<=np.min(activity[k-2:k+3]) and np.mean(activity[k+2:j+1])>1.):
        return None
    start=state.edge.b
    a,b,c=(start+(track[l]-track[state.end])/state.turn for l in (k-5,k,k+5))
    outcomes=[]
    for f,u,v in lines:
        if f!=state.edge.dest:
            continue
        tangent=(v-u)/abs(v-u)
        normal=1j*tangent
        ra,rb,rc=(dot(w-u,normal) for w in (a,b,c))
        if ra*rc>=0 or min(abs(ra),abs(rc))<.25 or abs(rb)>2. or abs(rc-ra)<.7*abs(c-a):
            continue
        # Check the real polyline, not the chord from approach to departure.
        # A turn around the end of a gate or a crossing and return must not snap.
        local=start+(track[k-5:k+6]-track[state.end])/state.turn
        signed=((local-u)*normal.conjugate()).real
        ids=np.flatnonzero((signed[1:]>=0)!=(signed[:-1]>=0))
        if len(ids)!=1:
            continue
        ix=ids[0]
        crossing=local[ix]+(local[ix+1]-local[ix])*signed[ix]/(signed[ix]-signed[ix+1])
        if not (0<=dot(crossing-u,tangent)<=abs(v-u)):
            continue
        outcomes.append(-rb*state.turn*normal)
    return outcomes[0] if len(outcomes)==1 else None
