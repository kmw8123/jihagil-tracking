"""Run the selected multi-floor tracker and optional surveyed radio as two independent streams."""
from .fallback import choose
from multifloor_heading.track import locate
from multifloor_heading.posterior import decode
import numpy as np

def estimate(d,g,survey=None):
    """survey supplies synchronized radio scores, calibration coordinates in g and timestamps."""
    base=locate(d,g,conf=.4,learned=False)
    if survey is None:return choose(base)
    quality=np.asarray(survey['quality'],float)
    clock=np.asarray(survey['t'],float)
    if quality.shape!=d['t'].shape or clock.shape!=d['t'].shape:raise ValueError("Shape")
    # Validity is decided independently for each tick. A radio outage does not erase motion.
    good=(quality>1e-6)&(clock<=d['t'])&(d['t']-clock<=.501)&d['valid']
    if not good.any():return choose(base)
    path=np.cumsum(.5*d['old']*d['gyro'])
    pred=decode(np.where(good[:,None],survey['logit'],0.),survey['points'],good,
        survey['pressure'],d['floor'],path,d['az'],np.where(good,quality,0.))['floor']
    return choose(base,pred,times=d['t'],radio_times=clock)
