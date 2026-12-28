"""Causal screen update and a conservative diagram-ink audit."""
from collections import Counter
from math import floor,ceil

import numpy as np
from unseen_site.static_map import CELL


def segment(d, level, a, b):
    """Visit every positive-length raster-cell interval, including endpoint cells.

    The fixed static map treats dark pixels as obstacles. This proxy includes
    text, tread lines and door symbols; it does not prove wall occupancy.
    """
    if level not in d[0]:
        return 'outside'
    grid=d[0][level]
    origin,rot,w,h=d[1][level]
    u=(a-origin)*rot/CELL
    v=(b-origin)*rot/CELL
    x,y=w*.5+u.real,h*.5-u.imag
    z,t=w*.5+v.real,h*.5-v.imag
    if min(x,z)<0 or min(y,t)<0 or max(x,z)>=w or max(y,t)>=h:
        return 'outside'
    def blocked(i,j):
        return grid[min(h-1,max(0,floor(j))),min(w-1,max(0,floor(i)))]<=0.
    if blocked(x,y) or blocked(z,t):
        return 'ink'
    cuts=[0.,1.]
    for left,right in ((x,z),(y,t)):
        if left!=right:
            cuts.extend((k-left)/(right-left)
                        for k in range(floor(min(left,right))+1,ceil(max(left,right))))
    cuts.sort()
    for lo,hi in zip(cuts,cuts[1:]):
        if lo<hi:
            mid=.5*(lo+hi)
            if blocked(x+(z-x)*mid,y+(t-y)*mid):
                return 'ink'
    return 'clear'


def limit(a,b):
    diff=b-a
    return a+diff*min(1.,1.5/max(1e-10,abs(diff)))


def display(base,anchored,events,sigma,d,guard=True):
    out=base.copy()
    active=False
    last=prev=level=None
    audit=Counter()
    travelled=0.
    for i,(a,b,approve) in enumerate(zip(base,anchored,events,strict=True)):
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            out[i]=np.nan
            active=False
            last=prev=level=None
            continue
        if a[2]!=b[2]:
            raise ValueError('Candidate may not change floor')
        z=complex(*a[:2])
        fl=int(a[2])
        changed=level!=fl
        if changed:
            active=False
        if approve:
            if changed:
                raise ValueError('Update before landing')
            active=True
            travelled=0.
        elif active:
            travelled+=abs(z-prev)
        desired=z
        if active:
            desired+=(complex(*b[:2])-z)/(1+(travelled*sigma/2.5)**2)
        moved=last is not None and abs(last-prev)>1e-8
        if changed and moved and abs(last-z)>1.500001:
            # Avoid jumping from an earlier offset to another map level.
            audit['level_gap']+=1
            out[i]=np.nan
            last=prev=level=None
            continue
        candidate=z
        if not changed and (active or moved):
            candidate=limit(last,desired)
            if abs(candidate-z)>1e-8 or moved:
                audit['checked']+=1
                chord=segment(d,fl,z,candidate)
                edge=segment(d,fl,last,candidate)
                if guard and (chord!='clear' or edge!='clear'):
                    audit['declined']+=1
                    if moved:
                        candidate=limit(last,z)
                        if segment(d,fl,last,candidate)!='clear' or (
                              abs(candidate-z)>1e-8 and segment(d,fl,z,candidate)!='clear'):
                            audit['rollback_missing']+=1
                            out[i]=np.nan
                            last=prev=level=None
                            active=False
                            continue
                        audit['rollback']+=1
                    else:
                        candidate=z
        if last is not None and abs(candidate-last)>1.500001:
            raise ValueError('Screen leap')
        if abs(candidate-z)>1e-8:
            audit['adjusted']+=1
        out[i,0:2]=(candidate.real,candidate.imag)
        prev,last,level=z,candidate,fl
    return out,audit


def inspect(d,base,stream):
    """Separate inherited display segments from changed paths and blend chords."""
    result=Counter()
    last=None
    for ref,point in zip(base,stream,strict=True):
        if not np.isfinite(point).all() or not np.isfinite(ref).all():
            result['missing']+=1
            last=None
            continue
        fl=int(point[2])
        p=complex(*point[:2])
        origin=complex(*ref[:2])
        adjusted=abs(p-origin)>1e-8
        if adjusted:
            result['chord_'+segment(d,fl,origin,p)]+=1
        if last is not None:
            old,level,moved=last
            if fl!=level:
                result['level_change']+=1
            elif abs(p-old)>1e-8:
                condition=segment(d,fl,old,p)
                result['motion_'+condition]+=1
                result[('changed_' if adjusted or moved else 'inherited_')+condition]+=1
        last=(p,fl,adjusted)
    return result
