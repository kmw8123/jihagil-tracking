"""Reference streaming adapter for the frozen continuity model. Half-second cadence."""
from collections import deque
import json
from pathlib import Path
import numpy as np
from .guard import strength
from .model import input_rows,rescale


def load_config():
    base=Path(__file__).resolve().parent
    coefficients=json.loads((base/'training.json').read_text('utf8'))['coefficients']
    guards=json.loads((base/'guard.json').read_text('utf8'))
    return coefficients,{k:v['config'] for k,v in guards.items()}


class StrideStream:
    """One instance per walk. Pressure at start determines the fixed branch."""

    def __init__(self,initial_pressure):
        if not np.isnan(initial_pressure) and not (0<initial_pressure<np.inf):
            raise ValueError('Invalid initial pressure')
        w,cfg=load_config()
        self.beta=w
        self.rule=cfg['pressure' if np.isfinite(initial_pressure) else 'inertial']
        # 24 teacher ticks + 7 smoothed ticks + at most 7 prior guard ticks.
        self.frames=deque(maxlen=40)
        self.p=deque([initial_pressure],maxlen=self.frames.maxlen+1)

    def advance(self,x,turn,valid,pressure,displacement):
        """Return the current corrected horizontal vector, never update older outputs."""
        x=np.array(x,float,copy=True)
        if x.shape!=(88,) or not np.isfinite(x).all() or not np.isfinite(turn):
            raise ValueError('Invalid half-second inertial features')
        if not np.isfinite(displacement) or not (np.isnan(pressure) or 0<pressure<np.inf):
            raise ValueError('Invalid displacement or pressure')
        if not self.rule[0]:
            return displacement
        self.frames.append((x,float(turn),bool(valid),displacement))
        self.p.append(pressure)
        features,angles,quality,v=(np.asarray(q) for q in zip(*self.frames))
        o=dict(X=features,turn=angles,valid=quality,p=np.asarray(self.p))
        inputs=input_rows(o,v)
        alpha=strength(inputs,self.rule)[-1]
        return displacement+alpha*(rescale(v[-1:],inputs[-1:],self.beta)[0]-displacement)
