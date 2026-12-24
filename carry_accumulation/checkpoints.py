"""Privileged diagnostic only. These inputs are not available to sensor inference."""
import numpy as np
from carry_cap.records import require

PERIODS = (5,15,30,60)
POLICIES = ('position','heading','both','two_points')


def replay(motion,point,eligible,hz,period,policy):
    """Return the prediction BEFORE each hypothetical position or direction update."""
    n = len(motion)
    require(hz in (1,2) and policy in POLICIES and period in PERIODS and n>0
            and point.shape==(n+1,) and point[0]==0 and motion.shape==(n,)
            and eligible.shape==(n,) and eligible.dtype==bool and np.isfinite(motion).all(),
            'Bad diagnostic input')
    interval = hz*period
    out = np.empty(n,complex)
    direct = np.r_[0j,motion.cumsum()]
    state = 0j
    heading = 1.+0j
    previous = 0
    counts = dict(scheduled=0,positions=0,bearings=0)
    for i,v in enumerate(motion,1):
        state += heading*v
        out[i-1] = state
        # The estimate at i is immutable, even when the reference becomes available.
        if i%interval or i==n:
            continue
        counts['scheduled'] += 1
        if not np.isfinite(point[i]):
            continue
        if policy in ('position','both','two_points'):
            state = point[i]
            counts['positions'] += 1
        if policy in ('heading','both') and eligible[i-hz:i].all():
            truth = point[i]-point[i-hz]
            delta = direct[i]-direct[i-hz]
            if abs(truth)>=.5 and abs(delta)>=.1:
                heading = np.exp(1j*np.angle(truth*delta.conjugate()))
                counts['bearings'] += 1
        if policy=='two_points':
            truth = point[i]-point[previous]
            delta = (direct[i]-direct[previous])*heading
            if min(abs(truth),abs(delta))>=1.5:
                angle = np.angle(truth*delta.conjugate())
                heading *= np.exp(.5j*np.clip(angle,-np.pi/6.,np.pi/6.))
                counts['bearings'] += 1
            previous = i
    return out,counts


def all_errors(motion,point,eligible,hz):
    rows = {}
    split = max(1,len(motion)//2)
    for period in PERIODS:
        branch = {}
        for policy in POLICIES:
            path,stats = replay(motion,point,eligible,hz,period,policy)
            early,_ = replay(motion[:split],point[:split+1],eligible[:split],hz,period,policy)
            np.testing.assert_array_equal(path[:split],early)
            branch[policy] = (abs(path-point[1:]),stats)
        rows[str(period)] = branch
    return rows
