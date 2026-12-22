"""Incremental decision interface on top of the primary tracker and top-16 matches."""
from collections import deque
import numpy as np
from stride_field.merge import HISTORY
from aihub71420.glide import Glide
from .evidence import LAGS,evidence
from .audit import admissible
from .steer import TimedFollow,votes

WINDOW=int(LAGS.max()+HISTORY.max()+1)
W_KEYS=('active','screen','take','goal','level','route')
D_KEYS=('route','z','level','v')


def recent_frames(data,keys,i):
    return {k:data[k][i] for k in keys}


class Live:
    def __init__(self,models,policy='future'):
        self.buffer=deque(maxlen=WINDOW)
        self.models=models
        self.controller=TimedFollow(policy)
        self.glide=Glide()
        self.policy=policy

    def step(self,view,mag):
        # The upstream code may reuse input buffers after this call.
        self.buffer.append(({k:np.array(view[k],copy=True) for k in W_KEYS},
                            {k:np.array(mag[k],copy=True) for k in D_KEYS}))
        w={k:np.asarray([s[0][k] for s in self.buffer]) for k in W_KEYS}
        m={k:np.asarray([s[1][k] for s in self.buffer]) for k in D_KEYS}
        a,active,x=evidence(w,m)
        available=admissible(w,a)
        value=0.
        if active[-1] and self.policy in ('fixed','smooth'):
            value=a['confidence'][-1]-.45
        elif active[-1]:
            suffix='now' if self.policy=='now' else 'future'
            models={k:r.predict(x[-1:]) for k,r in self.models.items() if k.endswith(suffix)}
            value=votes(a,models,self.policy)[-1]
        src=w['screen' if self.policy=='direct' else 'route'][-1]
        result,fire,pursuit=self.controller.step(src,w['active'][-1],available[-1],
                  active[-1],a['position'][-1],value)
        if self.policy in ('smooth','agreement'):
            z=complex(*result[:2])
            gain=.34 if abs(z-complex(*src[:2]))>1.e-6 else 0.
            result=self.glide.update(src,w['active'][-1],z,gain,w['take'][-1] or w['level'][-1]!=src[2])
        return result,fire,pursuit
