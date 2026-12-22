"""Follow-up after inspecting the sparse activations on development walks."""
import numpy as np
from route_transfer.online import cap, dot
from . import rank

NAMES=('direct','guarded','tempered','limited')


class Follow:
    def __init__(self,guarded):
        self.guarded=guarded
        self.last=None
        self.speed=0j
        self.length=0.

    def tick(self,prior,age,z,w):
        a=complex(*prior[:2])
        level=prior[2]
        if self.last is None:
            self.level=level
            self.last=self.previous=a
        if self.level!=level:
            self.level=level
            w=0.
        outage=rank.clip((age-4.)/20.)
        # A very reliable magnetic match may lie outside the old acceptance radius.
        radius=8.+40.*outage
        trust=rank.clip(w/.10)*rank.clip(2.-abs(z-a)/radius)
        trust*=outage if self.guarded else .30+.70*outage
        goal=a+trust*cap(z-a,radius)
        if not trust and abs(self.last-self.previous)<1.e-8:
            self.speed=a-self.last
            self.last=a
        else:
            delta=a-self.previous
            update=cap(.55*(goal-self.last-delta),1.1)
            move=delta+update
            if dot(move,self.speed)<-.50*abs(move)*abs(self.speed) and abs(self.speed)>.25:
                move=cap(move,.24)
            self.speed=cap(move,1.5)
            self.last+=self.speed
        self.previous=a
        return self.last.real,self.last.imag,level


def score(p,tempered):
    return np.sqrt(p) if tempered else p


def track(f,step,data,net):
    p=rank.rate(net,data['x'])
    return {k:rank.trace(f,step,data['z'],score(p,k),True) for k in (False,True)}


def render(base,age,tracks):
    views={'prior':base}
    for name in NAMES:
        display=Follow(name in ('guarded','limited'))
        z,w=tracks[name in ('tempered','limited')]
        views[name]=np.array([display.tick(*r) for r in zip(base,age,z,w,strict=True)])
    return views
