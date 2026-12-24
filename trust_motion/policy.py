"""One set of thresholds for every building. No marker data."""
import numpy as np
from route_transfer.online import cap
from yaw_anchor.motion import reverse
from . import check

ARMS=('previous','always','soft','stable')


def apply(base,alt,scores,arm):
    check(arm in ('stable','soft') and base.shape==alt.shape==(len(scores),3)
          and np.array_equal(base[:,2],alt[:,2],equal_nan=True) and np.isfinite(scores).all(),
          'Invalid tracks')
    out=base.copy()
    z=None
    last=-1
    velocity=0j
    active=False
    mean=weight=0.
    for i,(a,b,u) in enumerate(zip(base,alt,scores,strict=True)):
        if not i or not np.isfinite(a).all() or a[2]!=base[i-1,2]:
            mean=weight=0.
            velocity=0j
            active=False
        if not np.isfinite(a).all():
            continue
        here=complex(*a[:2])
        if z is None:
            z=here
            last=i
            continue
        mean=.75*mean+.25*u
        if mean>.075:
            active=True
        elif mean<.01:
            active=False
        target=float(active) if arm=='stable' else min(1.,max(0.,mean*4.))
        weight+=min(.25,max(-.25,target-weight))
        step=cap(here+weight*(complex(*b[:2])-here)-z,1.5*(i-last))
        if weight>0. and reverse(velocity,step):
            step=0j
        velocity=step
        z+=step
        last=i
        out[i,:2]=z.real,z.imag
    return out
