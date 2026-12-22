"""Intervene only during inconsistent directions. A persistent correction is released."""
from math import isfinite
import numpy as np
from aihub71420.glide import cap
from aihub71420.braking import dot
from .bounded import project

METHODS=('backward','both','sudden','slow')


class Guard:
    def __init__(self,policy='both'):
        if policy not in METHODS:
            raise ValueError('Unknown guard')
        self.policy=policy
        self.pos=None
        self.floor=None
        self.move=0j
        self.active=0j
        self.rejected=None
        self.events=0

    def step(self,s,v,block):
        z=complex(*s[:2])
        f=s[2]
        if not np.isfinite(z) or not isfinite(f):
            self.pos=self.floor=self.rejected=None
            self.move=self.active=0j
            return tuple(s)
        if not np.isfinite(v):
            raise ValueError('Nonfinite step')
        if self.pos is None:
            self.pos=z
        move=cap(z-self.pos,1.5)
        same=self.floor==f and not block
        # Protect genuine reversals and sustained evidence for a large offset.
        turning=dot(v,self.active)<0. and min(abs(v),abs(self.active))>.10
        conflict=abs(v-move)>.50
        backward=dot(move,v)<0. and abs(v)>.10
        sudden=dot(move,self.move)<0. and abs(self.move)>.10
        slow=abs(v)<=.10 and abs(move)>.50
        consent={'backward':backward,'both':backward or sudden,
                 'sudden':sudden,'slow':backward or sudden or slow}[self.policy]
        residual=move-v
        persistent=self.rejected is not None and dot(self.rejected,residual)>0.
        if same and conflict and consent and not turning and not persistent:
            # The old screen trajectory is not fed back into the estimator.
            goal=self.pos+v+.20*residual
            self.events+=1
            self.rejected=residual
        else:
            goal=z
            self.rejected=None
        new=project(goal,self.pos,z,1.)
        self.move=new-self.pos if same else 0j
        self.active=v if same else 0j
        self.pos=new
        self.floor=f
        return new.real,new.imag,f


def guarded(w,key):
    ctl=Guard(key)
    s=w['screen']
    block=w['take']|(s[:,2]!=w['level'])
    view=np.array([ctl.step(*row) for row in zip(s,w['active'],block,strict=True)])
    return view,ctl.events
