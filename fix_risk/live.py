"""Half-second measurement filter for the research controller. No labels or route IDs."""
import numpy as np
from . import evidence, experts


class Gate:
    """Input one half-second frame at a time, including those without a scan.

    upstream computes the two-station estimate and 43 features of just
    the newest packet in (previous_tick, tick]. The application supplies
    displacement and the original target before accepting that measurement.
    """
    def __init__(self, classifier):
        self.model = classifier
        self.reset()

    def reset(self):
        self.window = evidence.Window()
        self.last = None

    def update(self, stamp, level, step, prior, target, observation, extras):
        if not np.isfinite(stamp) or (self.last is not None and abs(stamp-self.last-.5)>1.e-6):
            raise ValueError('Expected the next half-second frame')
        values = np.asarray(extras, dtype=float)
        fix = np.asarray(observation, dtype=float)
        if values.shape!=(len(experts.NAMES),) or not np.isfinite(values).all() or fix.shape!=(4,):
            raise ValueError('Malformed frame')
        row = self.window.update(level,step,prior,target,fix)
        self.last = stamp
        if row is None:
            # Controller still needs explicit floor conflicts to clear old evidence.
            return fix.copy(),None
        x = np.round(np.r_[row,values],6).astype('f4')
        p = float(self.model.predict_proba(x[None])[0,1])
        if not 0. <= p <= 1.:
            raise ValueError('Invalid risk')
        if p >= evidence.THRESHOLD:
            return np.full(4,np.nan),p
        return fix.copy(),p
