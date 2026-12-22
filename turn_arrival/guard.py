"""Additional exploratory checks. Move horizontally only if the level is inconsistent."""
import numpy as np
from aihub71420.glide import cap
from .exterior import measure


def bridge(plan,anchors,s,v,gps,m):
    """Allow a recent exterior fix to propagate through a short radio gap."""
    z,f=anchors
    base=s[:,0]+1j*s[:,1]
    delta=np.cumsum(v)
    loc,valid=gps
    out={k:x.copy() for k,x in m.items()}
    start=None
    ref=0j
    for i,current in enumerate(base):
        prior=plan.outside(current)
        if start is not None and i-start>60:
            start=None
        if start is None:
            if prior>0 and ((i==0) or (m['ok'][i] and abs(current-m['point'][i])<3.)):
                start=i
                ref=current
            continue
        pred=ref+delta[i]-delta[start]
        if plan.outside(pred)<=0.:
            start=None
            continue
        if valid[i] and plan.outside(loc[i])>0 and abs(loc[i]-pred)<10.:
            pred=.65*pred+.35*loc[i]
        distance=abs(z-pred)
        k=distance.argmin()
        if distance[k]>8. or np.min(distance[f!=f[k]],initial=np.inf)-distance[k]<4.:
            continue
        if m['ok'][i] and m['level'][i]!=s[i,2]:
            continue
        if s[i,2]!=f[k] and prior>-3.:
            out['idx'][i]=k
            out['ok'][i]=True
            out['level'][i]=f[k]
            out['point'][i]=pred+.5*(z[k]-pred)
    return out


def gated(s,m,ttl):
    out=s.copy()
    pos=None
    run=0
    selected=None
    remaining=0
    for i,row in enumerate(s):
        target=complex(*row[:2])
        if pos is None:
            pos=target
        if m['ok'][i]:
            run=run+1 if run and m['idx'][i]==m['idx'][i-1] else 1
        else:
            run=0
        if run>=3:
            selected=m['level'][i]
            if selected!=row[2]:
                target=m['point'][i]
                remaining=ttl
        if selected==row[2]:
            remaining=0
        if remaining:
            out[i,2]=selected
            remaining-=1
        pos+=cap(target-pos,1.5)
        out[i,:2]=pos.real,pos.imag
    return out


def alternatives(plan,anchors,s,v,gps):
    m=measure(plan,anchors,s,v,gps)
    extended=bridge(plan,anchors,s,v,gps,m)
    return dict(guarded=gated(s,m,6),longer=gated(s,m,20),propagated=gated(s,extended,6))
