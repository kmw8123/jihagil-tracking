"""Bounded-memory replay interface using the same fitted estimator as batch evaluation."""
from collections import deque
import numpy as np
from stride_field.signature import profile,pick,HORIZON
from stride_field.merge import HISTORY,align
from field_timing.rejoin import Rejoin
from .shape import local,match
from .align import corrected,combine
from .filter import Transport


class Matcher:
    def __init__(self,bank,model):
        self.bank=bank
        self.model=model
        self.buffer=deque(maxlen=HORIZON)

    def step(self,v,f,field,valid):
        self.buffer.append((v,f,np.array(field,copy=True),valid))
        q=profile(*(np.asarray(c) for c in zip(*self.buffer)))
        current=match(local(pick(q,slice(-1,None))),self.bank,self.model)
        return dict({k:x[0] for k,x in current.items()},v=v,level=f)


class Live:
    """Old matches and early screens are immutable upstream measurements."""
    def __init__(self,option='fused',policy=None):
        if option not in ('relative','rotated','fused'):
            raise ValueError('Unknown retriever')
        self.option=option
        self.buffer=deque(maxlen=1+int(HISTORY[-1]))
        self.display=Rejoin(False)
        self.controller=None if policy is None else Transport(policy)

    def step(self,old,new,w):
        def snapshot(d):
            return {k:np.array(x,copy=True) for k,x in d.items()}
        self.buffer.append((snapshot(old),snapshot(new)))
        def arrays(i):
            return {k:np.asarray([r[i][k] for r in self.buffer]) for k in self.buffer[-1][i]}
        data=arrays(1)
        a=align(data,'route') if self.option=='relative' else corrected(data)
        if self.option=='fused':
            a=combine(align(arrays(0),'route'),a)
        s=w['screen']
        z=a['position'][-1]
        allow=(np.isfinite(s).all() and np.isfinite(z) and np.isfinite(w['goal'])
               and w['level']==s[2]==a['level'][-1] and not w['take'])
        ready=allow and a['ok'][-1] and abs(z-complex(*s[:2]))>=.75
        view=self.display.step(w['route'],w['active'],allow,ready,z,a['confidence'][-1])[0]
        if self.controller is None:
            return view
        return self.controller.update(view,w['active'],w['take'] or view[2]!=w['level'])
