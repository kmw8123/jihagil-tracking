"""NumPy inference for a live stream of synchronised phone IMU samples."""
from pathlib import Path
import json
import numpy as np
try:
    from . import motion
except ImportError:
    import motion

class CarryDistance:
    """Call once per second with a rolling buffer and times relative to session start.

    Keep all samples whose relative timestamp t lies in (end_s-2, end_s].
    Include the initial reading at t=0 during startup. Return None on data gaps.
    """
    def __init__(self,weights=Path(__file__).with_name('weights.json')):
        self.model=json.loads(Path(weights).read_text(encoding='utf8'))
        if self.model['input_channels']!=motion.CH:raise ValueError('Channel order mismatch')
        for m in self.model['members']:
            m['weights']=[(np.asarray(w,np.float32),np.asarray(b,np.float32))
                          for w,b in m['weights']]

    def estimate(self,timestamp_s,accel_mps2,gyro_radps,end_s):
        if end_s<1 or not np.isfinite(end_s) or len(timestamp_s)<2:return None
        t=np.asarray(timestamp_s,np.float64)
        if end_s<2 and t[0]>.02:return None
        raw=np.column_stack([accel_mps2,gyro_radps])
        try:x,ok=motion.bins(t,raw,[end_s])
        except ValueError:return None
        if not ok[0]:return None
        distance=float(motion.predict(motion.signals(x),self.model)[0])
        return distance if np.isfinite(distance) else None
