"""Live selection uses the two surveyed models, without the name of the reception profile."""
from collections import deque
import numpy as np
from .live import Walk,Display
from .selection import investigate,choose


class Reselect:
    def __init__(self):
        self.rows=deque(maxlen=24)

    def step(self,level,v,z,radio,take,loc,w,point,score):
        self.rows.append((level,v,z,radio,take,loc.copy(),w.copy(),point.copy(),score.copy()))
        f,a,b,r,k,x,y,p,q=map(np.asarray,zip(*self.rows))
        d=dict(prior=np.c_[np.zeros((len(f),2)),f],take=k,active=a)
        choices=investigate(d,b,dict(z=x,w=y),dict(z=p,w=q))[0]
        return choose(r,choices)[-1]


class SelectDisplay(Display):
    def __init__(self,tracker,search,t0,start,pressure):
        super().__init__(tracker,search,t0,start,pressure,'steady')
        self.reselect=Reselect()

    def step(self,t,level,v,z,radio):
        s=self.search
        rough=s.fix(level,v,z,radio)
        args=radio,s.skip,self.tracker.location,self.tracker.weight,s.point,s.score
        self.target=self.reselect.step(level,v,rough,*args)
        return self.joint.step(t,level,v,self.target,*args)[self.choice]


class Tracker(Walk):
    """Pass spatial points and the two reference maps trained for this building."""
    def __init__(self,*,t0,start,pressure,points,atlas,net,survey,match,transitions=None):
        super().__init__(t0=t0,start=start,pressure=pressure,points=points,atlas=atlas,
                         net=net,survey=survey,match=match,choice='steady',transitions=transitions)
        self.view.xy.screen=SelectDisplay(self.view.xy,self.search,t0,start,pressure)
