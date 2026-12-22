"""A decision at t can first affect the display at t+1."""
import numpy as np
from aihub71420.glide import cap

POLICIES=dict(main=(4.,16,True),short=(4.,4,True),long=(4.,24,True),
              once=(4.,16,False),equal=(1.,16,True),strict=(8.,16,True))


def decide(p,cost):
    if cost<0. or not np.isfinite(cost):
        raise ValueError('Invalid cost')
    gain,loss=np.moveaxis((p['route']+p['session'])*.5,2,0)
    use=p['ok']
    if (not np.isfinite(gain[use]).all() or not np.isfinite(loss[use]).all()
            or not np.isfinite(p['z'][use]).all()):
        raise ValueError('Missing decision input')
    scores=np.where(use,gain-cost*loss,-np.inf)
    row=np.arange(len(scores))
    k=scores.argmax(1)
    value=scores[row,k]
    return dict(z=p['z'][row,k],key=k,select=value>=.10,value=value)


class Carry:
    def __init__(self,ttl=16,confirm=True):
        self.ttl=ttl
        self.confirm=confirm
        self.floor=None
        self.pos=None
        self.clear()

    def clear(self):
        self.age=self.gap=0
        self.goal=None
        self.locked=False

    def step(self,screen,v,usable,select,z):
        f=screen[2]
        base=complex(*screen[:2])
        if not np.isfinite(base) or not np.isfinite(f):
            self.clear()
            self.pos=self.floor=None
            return tuple(screen),False,False
        if not np.isfinite(v):
            raise ValueError('Non-finite motion')
        if self.pos is None:
            self.pos=base
        if not usable or f!=self.floor:
            self.clear()
        self.floor=f
        if self.goal is not None:
            self.goal+=v
            self.gap+=1
            self.age+=1
            if (self.gap>(self.ttl if self.locked else 4)
                    or (self.locked and abs(self.goal-base)<1.)):
                self.clear()
        active=self.locked
        target=self.goal if active else base
        self.pos+=cap(target-self.pos,1. if active and abs(v)<.2 else 1.5)
        # The current observation may update the state for the next tick only.
        started=False
        if usable and select and np.isfinite(z):
            if self.goal is not None and abs(z-self.goal)>4.:
                self.clear()
            if self.goal is None:
                self.goal=z
            else:
                self.goal+=.5*(z-self.goal)
            self.gap=0
            if not self.locked and (not self.confirm or self.age>=2):
                self.locked=True
                started=True
        return (self.pos.real,self.pos.imag,f),active,started


def render(w,p,policy):
    cost,ttl,confirm=POLICIES[policy]
    dec=decide(p,cost)
    s=w['screen']
    usable=~w['take']&(s[:,2]==w['level'])&np.isfinite(s).all(1)
    tracker=Carry(ttl,confirm)
    output=[tracker.step(*args) for args in zip(s,w['active'],usable,dec['select'],dec['z'],strict=True)]
    view,on,started=(np.asarray(col) for col in zip(*output))
    np.testing.assert_array_equal(view[:,2],s[:,2])
    return view,dict(dec,active=on,started=started)
