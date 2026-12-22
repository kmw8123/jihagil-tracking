"""One tick at a time from existing sensor models. No marker clock, IDs, or user route."""
from collections import deque
import numpy as np
from .score import batch,initialize,select
from .pool import WINDOW
from .follow import decision,Follow

KEYS=('screen','active','level','take','fix')
MATCH=('route','z','level')


def row(d,i,keys):
    return {k:d[k][i] for k in keys}


class Live:
    def __init__(self,models):
        self.cache=deque(maxlen=WINDOW)
        self.models=models
        self.display=Follow()

    def step(self,w,a,b):
        def small(x,keys):
            return {k:np.array(x[k],copy=True) for k in keys}
        self.cache.append((small(w,KEYS),small(a,MATCH),small(b,MATCH)))
        def collect(col):
            return {k:np.array([r[col][k] for r in self.cache]) for k in self.cache[0][col]}
        data=initialize(*(collect(k) for k in range(3)))
        t=np.array([len(self.cache)-1])
        z=np.array([[complex(*w['screen'][:2])]])
        p=select(batch(data,t,z,self.models,False),0)
        dec=decision(p,'pool')
        v,accept,active=self.display.step(w['screen'],w['active'],p['usable'][0],
                             dec['select'][0],dec['z'][0],dec['gain'][0])
        return v,accept,active,p
