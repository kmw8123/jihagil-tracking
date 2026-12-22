"""In-memory optional RF adapter. No private model data is returned to disk."""
import numpy as np
from .data import Inputs
from .model import Fingerprint


def fit_site(cache,year,archive=None):
    """Train from the original local bundle. Keep this object on the trusted host."""
    source=Inputs(cache,str(year),archive)
    examples=((radio,t,speed,y) for _,radio,t,speed,y in source.records("train"))
    return Fingerprint(examples)


def on_filter_clock(estimate,clock):
    """Map 0.5-second RF fixes to another filter clock by last-observation hold.

    Columns: east m, north m, floor number, support score. The support score
    is uncalibrated. NaN position with zero support denotes no usable signal.
    """
    t=np.asarray(clock,dtype=np.float64)
    if t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError("Expected an ordered clock in seconds")
    output=np.full((len(t),4),np.nan)
    output[:,3]=0.
    ix=np.floor(t*2).astype(np.int64)-1
    okay=(ix>=0)&(ix<len(estimate))
    output[okay]=estimate[ix[okay]]
    return output
