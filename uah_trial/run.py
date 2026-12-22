"""Assemble all displays given strictly sensor-only inputs."""
import numpy as np
from . import tracker, vertical, compare


def replay(a, projected, inertial, plan, events, cores):
    if {'mark','POSI','reference','route','device'} & set(a):
        raise ValueError('Unexpected labels')
    out = dict(projected)
    old = projected[compare.CONTROL]
    revised = vertical.predict(a['pressure'],a['start'][3],float(a['height']),old[:,2])
    visible = np.isfinite(old).all(1)
    out['floor_only'] = old.copy()
    out['floor_only'][visible,2] = revised[visible]
    out['inertial'] = tracker.estimate(a,None,inertial,{})
    out['map'] = tracker.estimate(a,plan,inertial,{},cores=cores)
    out['cosine'] = tracker.estimate(a,plan,inertial,events,learned=False,cores=cores)
    out['fused'] = tracker.estimate(a,plan,inertial,events,cores=cores)
    return out
