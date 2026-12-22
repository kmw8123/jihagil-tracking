"""Use training marker pairs as directional map constraints, not exact facility geometry."""
from dataclasses import dataclass
import numpy as np
from tracking.train import xy
from aihub71420.glide import cap


@dataclass(frozen=True)
class Link:
    entry: complex
    leave: complex
    origin: float
    dest: float
    ticks: int
    support: int
    winding: int=0


def fit_map(marks,origin,rotations=None):
    groups={}
    for i,y in enumerate(marks):
        loc=xy(y,origin)
        z=loc[:,0]+1j*loc[:,1]
        for j,k in enumerate(np.flatnonzero(np.diff(y[:,3]))):
            tag=z[k],z[k+1],y[k,3],y[k+1,3]
            t,spin=groups.setdefault(tag,([],[]))
            t.append(2*(y[k+1,0]-y[k,0]))
            if rotations is not None:
                spin.append(rotations[i][j])
    result=[]
    for key,(t,spin) in groups.items():
        if len(t)>=2 and 8<=np.median(t)<=160:
            winding=int(np.sign(np.median(spin))) if spin else 0
            result.append(Link(*key,int(round(np.median(t))),len(t),winding))
    return result


def lookup(bank,screen,t,direction,by_turn=False):
    """Soft evidence from observed approach, origin-floor history and current proximity."""
    if abs(direction)!=1 or t<0 or t>=len(screen):
        raise ValueError('Bad proposal')
    proposals=[]
    now=complex(*screen[t,:2])
    for link in bank:
        if (link.winding if by_turn else np.sign(link.dest-link.origin))!=direction:
            continue
        # The event predictor can fire several seconds before the labelled exit.
        age=max(8,link.ticks-8)
        j=t-np.rint(age*np.array([.65,.8,1.,1.15,1.3])).astype(int)
        if (j>=0).sum()<3:
            continue
        prev=screen[j[j>=0]]
        dist=abs(prev[:,0]+1j*prev[:,1]-link.entry)
        support=(prev[:,2]==link.origin)&np.isfinite(prev).all(1)
        if support.sum()<2:
            continue
        source=float(np.median(dist[support]))
        target=abs(now-link.leave)
        if source>12. or not np.isfinite(target):
            continue
        merit=source+.3*min(target,16.)+5.*(1.-support.mean())
        if merit<=14.:
            proposals.append((merit,link))
    if not proposals:
        return None
    best,link=min(proposals,key=lambda item:item[0])
    if any(cost<best+2. and r.dest!=link.dest for cost,r in proposals):
        return None
    return link


def render(screen,steps,links,mode):
    """Activate a map hypothesis for up to eight seconds; cap even the return to baseline."""
    if mode not in ('joint','floor','position','dead_reckon'):
        raise ValueError('Unknown policy')
    if not np.isfinite(screen).all() or not np.isfinite(steps).all() or len(steps)!=len(screen):
        raise ValueError('Incomplete base display')
    out=screen.copy()
    anchor=None
    pos=None
    age=0
    fired=0
    for t,s in enumerate(screen):
        z=complex(*s[:2])
        if t in links:
            anchor=links[t]
            age=0
            fired+=1
            carried=anchor.leave
        if anchor and (age>=16 or s[2] not in (anchor.origin,anchor.dest)):
            anchor=None
        if anchor:
            if mode!='position':
                out[t,2]=anchor.dest
            if age>=8:
                carried+=steps[t]
            if mode!='floor':
                goal=carried if mode=='dead_reckon' else anchor.leave
                # Gradual release after four seconds at a possible landing.
                alpha=max(0.,min(1.,(16.-age)/8.))
                z+=alpha*(goal-z)
            age+=1
        if pos is None:
            pos=z
        pos+=cap(z-pos,1.5)
        out[t,:2]=(pos.real,pos.imag)
    return out,fired
