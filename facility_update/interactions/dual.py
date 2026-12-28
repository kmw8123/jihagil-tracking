"""Causal shadow state without GNSS; never switch by scored error."""
import numpy as np
from ..motion_fix.train import course

def widths(msg):
    (ids,_,_,radii,_),est=msg
    return {i:max(3.,r,d) for i,r,d in zip(ids,radii,est,strict=True)}

def display(raw,free,full,slope,radii):
    a,ea=free
    b,eb=full
    x=np.full_like(a,np.nan)
    y=x.copy()
    shown=np.zeros((2,2))
    radius=None
    length=0.
    acquired=False
    for i,step in enumerate(course(raw)):
        length+=abs(step)
        if eb[i,0]:radius=radii[i]
        if ea[i,1:].any():
            acquired=True
            length=0.
        if not np.isfinite(a[i]).all() or not np.isfinite(b[i]).all() or a[i,2]!=b[i,2]:
            continue
        if not acquired:
            targets=np.stack([b[i,:2],b[i,:2]])
        else:
            q=(length*slope)**2
            alpha=0. if radius is None else q/(q+radius**2)
            targets=np.stack([a[i,:2],a[i,:2]+alpha*(b[i,:2]-a[i,:2])])
        delta=targets-shown
        shown+=delta*np.minimum(1.,1.5/np.maximum(1e-12,np.linalg.norm(delta,axis=1)))[:,None]
        for j,target in enumerate((x,y)):
            target[i,:2]=shown[j]
            target[i,2]=a[i,2]
    return dict(first=x,distance=y)
