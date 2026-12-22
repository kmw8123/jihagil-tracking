"""Limit lateral jumps relative to one trusted prior anchor and the recent walking arc."""
import numpy as np
from gap_recovery.model import reliability
from .model import limits


def project(z,quality,v,level,excluded,radio):
    valid,start = limits(level,excluded|~np.isfinite(z))
    i = np.arange(len(v))
    strong = valid&(quality>=.1)
    consistent = np.r_[False,abs(np.diff(z)-v[1:])<=1.5]
    good = strong&np.r_[False,strong[:-1]]&consistent&(i>start)
    j = np.maximum.accumulate(np.where(good,i,-1))
    old = j.clip(0)
    motion = np.cumsum(v)
    step = motion-motion[old]
    distance = np.cumsum(abs(v))
    walk = distance-distance[old]
    predicted = z[old]+step
    error = z-predicted
    edit = valid&~radio&~strong&(j>=start)&(i-j<=24)&(abs(step)>=2.)&(abs(error)>5.)
    unit = step/np.maximum(abs(step),1.e-8)
    local = error*unit.conj()
    along = 3.+.25*walk
    across = 2.+.12*walk
    bounded = local.real.clip(-along,along)+1j*local.imag.clip(-across,across)
    return np.where(edit,predicted+unit*bounded,z)


def targets(d,level,joint):
    q = reliability(d['pts'],d['p'],level,d['z'])
    def guard(v):return project(d['z'],q,v,level,d['take'],d['radio'])
    return dict(projection=guard(d['active']),guard=guard(joint))
