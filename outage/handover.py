"""Smooth changes of the radio weight, starting at the unmodified map filter."""
import numpy as np
from route_transfer.online import cap


def render(base,mixed,age):
    if (base.shape!=mixed.shape or base.shape!=(len(age),3) or np.isnan(age).any()
            or (age<0.).any() or not np.array_equal(base[:,2],mixed[:,2],equal_nan=True)
            or not np.array_equal(np.isfinite(base),np.isfinite(mixed))):
        raise ValueError('Clock or floor mismatch')
    result = base.copy()
    weight = 0.
    prior = None
    prev = None
    for i,seconds in enumerate(age):
        # An age of infinity means no scan has arrived since launch.
        if not np.isfinite(seconds) or not np.isfinite(base[i]).all():
            prior = None
            weight = 0.
            continue
        x,y = complex(*base[i,:2]),complex(*mixed[i,:2])
        # A fresh fix has a 1.5 s rise time. The weight fades if subsequent
        # corrections stop, even if the last scan was very confident.
        target = np.exp(-max(0.,seconds-5.)/20.)
        weight += (target-weight)*(.30 if target>=weight else .14)
        if prior is None:
            prior = x if i==0 or not np.isfinite(result[i-1]).all() else complex(*result[i-1,:2])
            prev = prior
        # Follow the smoother track's motion immediately but distribute
        # changes in the discrepancy with the original over several frames.
        step = (y-prev)*.85
        prediction = prior+cap(step,1.25)
        desired = x+(y-x)*weight
        adjusted = prediction+cap(.30*(desired-prediction),.90)
        prior += cap(adjusted-prior,1.5)
        prev = y
        result[i,:2] = prior.real,prior.imag
    return result
