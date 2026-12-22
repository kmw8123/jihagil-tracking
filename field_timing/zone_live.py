"""Single-tick interface for a distance-weighted field correction."""
from collections import deque
import numpy as np
from stride_field.merge import align,HISTORY
from .rejoin import Rejoin
from .live import D_KEYS


class ZoneLive:
    def __init__(self):
        self.matches=deque(maxlen=int(HISTORY[-1])+1)
        self.display=Rejoin(False)

    def step(self,w,data):
        self.matches.append({k:np.array(data[k],copy=True) for k in ('z','route','v','level')})
        p={k:np.asarray([r[k] for r in self.matches]) for k in D_KEYS}
        a=align(p,'route')
        s=w['screen']
        z=a['position'][-1]
        allowed=(np.isfinite(s).all() and np.isfinite(z) and np.isfinite(w['goal'])
                 and w['level']==s[2]==data['level'] and not w['take'])
        valid=allowed and a['ok'][-1] and abs(z-complex(*s[:2]))>=.75
        return self.display.step(w['route'],w['active'],allowed,valid,z,a['confidence'][-1])
