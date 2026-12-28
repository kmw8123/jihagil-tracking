"""Live displacement correction using matched stair areas, not stair centre snaps."""
import numpy as np
from .geometry import paired

def pull(pt,groups,radius):
    # Repeated flights in one core never compete or vote multiple times.
    choices=[]
    for flights in groups.values():
        points=np.array([q[1] for q in flights])
        center=points.mean()
        margin=max(2.5,float(abs(points-center).max())+.75)
        space=abs(pt-center)-margin
        choices.append((space,center))
    choices.sort(key=lambda e:e[0])
    if not choices:return None
    gap,z=choices[0]
    if gap<=0 or gap>min(15,max(4,2*radius)):return None
    if len(choices)>1 and choices[1][0]-gap<=5:return None
    gain=radius**2/(radius**2+4**2)
    return (z-pt)*gain*gap/abs(z-pt)

def correct(track,pressure,marks,events,slope,start):
    actual=track.copy()
    floor=start[3]
    old=shown=0j
    drift=0j
    used=0;age=0.;changes=0;valid=0
    for i,r in enumerate(track):
        if not np.isfinite(r).all():continue
        p=complex(*r[:2])
        age+=abs(p-old)
        old=p
        if events[i,:2].any():
            drift*=.5
            age*=.5
        next_floor=r[2]
        if next_floor!=floor:changes+=1
        if abs(next_floor-floor)==1 and i>=3:
            q=pressure[max(0,i-12):i+2]
            if np.isfinite(q).all() and (q>0).all() and (
                    (next_floor-floor)*(-8434.5*np.log(q[-1]/q[0]))>=.6):
                valid+=1
                move=pull(p+drift,paired(marks,floor,next_floor),max(.5,slope*age))
                if move is not None:
                    drift+=move
                    age=0.
                    used+=1
        floor=next_floor
        delta=p+drift-shown
        shown+=delta*min(1.,1.5/max(1.e-10,abs(delta)))
        actual[i,:2]=shown.real,shown.imag
    return actual,dict(changes=changes,with_pressure=valid,corrected=used)
