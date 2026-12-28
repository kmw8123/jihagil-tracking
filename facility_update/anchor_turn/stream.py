"""Use only the control's observed fixes, never future fixes or correct positions."""
from math import hypot
from cmath import rect
from .train import angle,np
from ..anchor_guard.stream import Pair

def candidate(recent,t,z,w,travel,kind,slope,stairs_only):
    best=None
    for then,p,width,start,tag in recent:
        if not 2<=t-then<=40:continue
        with_stair='stairs' in (kind,tag)
        if stairs_only and not with_stair:continue
        u,v=z-p,travel-start
        spread=hypot(width,w)
        if min(abs(u),abs(v))<max(6.,spread):continue
        turn=angle(u,v)
        if turn is None:continue
        rank=spread/abs(v)
        if best is None or rank<best[0]:
            best=(rank,turn*(slope**2/(slope**2+rank**2)),with_stair)
    return best

def observe(pair,tm):
    # The sensor-independent branch supplies the displayed anchor if both have one.
    for branch in (pair.free,pair.full):
        if branch.anchor is None:continue
        for key,last in branch.last.items():
            if last==tm:return (*branch.anchor,key)
    return None

def expire(turn,age):
    return turn*max(0.,1.-age/15.) if 0<age<15 else 0.

def predict(start,frames,coef,stairs_only):
    control,active=Pair(start,True),Pair(start,True)
    recent=[(frames[0][0]-.5,0j,.5,0j,'origin')]
    motion=0j
    last=-np.inf
    yaw=0.
    history=[];out=[]
    for c in frames:
        tm,step,fl,levels,slope=c[:5]
        theta=expire(yaw,tm-last)
        corrected=(tm,step*rect(1.,theta),*c[2:]) if theta else c
        value,taken,blocked=active.advance(corrected)
        out.append(value)
        control.advance(c)
        motion+=step
        event='none'
        if np.isfinite(fl):
            fix=observe(control,tm)
            if fix:
                z,w,kind=fix
                recent=[p for p in recent if tm-p[0]<=40]
                best=candidate(recent,tm,z,w,motion,kind,slope,stairs_only)
                if best is not None:
                    _,v,stair=best
                    last=tm
                    yaw=coef*v
                    event='stairs' if stair else 'other'
                recent.append((tm,z,w,motion,kind))
        history.append((event,bool(theta and step),taken,blocked))
    return np.array(out),history,[]
