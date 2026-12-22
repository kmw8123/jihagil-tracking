"""Bounded-memory GPS weight and position control downstream of phone IMU and visit models.

Advance exactly once per half second. A missing visit is None. Call reset for an
interruption in either input track. No future times or route hints are accepted.
"""
from collections import deque
from math import exp,isfinite


def limit(step,radius):
    return step*min(1.,radius/max(1.e-9,abs(step)))


def dot(a,b):
    return (a*b.conjugate()).real


class LiveBlend:
    def __init__(self):
        self.reset()

    def reset(self):
        self.i=-1
        self.floor=None
        self.evidence=deque(maxlen=11)
        self.vote=0.
        self.u=0j
        self.weight=0.
        self.last=-100
        self.prev_step=0j
        self.mixed=self.target=self.magnetic=self.screen=0j

    def update(self,gps,off,level,step,visit=None):
        """Receive metric planar coordinates as complex values. visit=(position, score)."""
        point,score=visit if visit is not None else (0j,0.)
        if not (all(isfinite(abs(q)) for q in (gps,off,step,point)) and
                isfinite(level) and isfinite(score) and 0.<=score<=1.):
            raise ValueError('Invalid location, floor or visit')
        self.i+=1
        changed=level!=self.floor
        if changed:
            self.evidence.clear()
            self.vote=0.
            self.u=0j
            self.last=-100
        self.floor=level
        self.u+=step
        self.evidence.append((self.i,point-self.u,score))
        support=sum(q>=.60 and (self.i-j)%2==0 and abs(p-(point-self.u))<=4.
                    for j,p,q in self.evidence)
        trust=score>=.60 and support>=2
        if not changed:
            self.vote*=exp(-.5/12.)
            if self.i%2==0 and trust:
                w=min(1.,max(-1.,(abs(off-point)-abs(gps-point))/6.))
                self.vote=min(4.,max(-4.,self.vote+w))
        self.weight=min(1.,max(0.,self.vote/2.))
        if not self.i:
            self.mixed=self.target=self.magnetic=self.screen=off
            return self.screen
        destination=gps*self.weight+off*(1.-self.weight)
        self.mixed+=limit(destination-self.mixed,1.5)
        if trust and not changed:
            est=self.target+step
            observed=self.mixed+limit(point-self.mixed,18.)
            self.target=.65*est+.35*observed
            self.last=self.i
        else:
            self.target=self.mixed
        if abs(self.target-self.mixed)>18.:
            self.target=self.mixed+limit(self.target-self.mixed,18.)
        move=self.target-self.magnetic
        if not changed and self.i-self.last<24 and abs(step)>.15:
            unit=step/abs(step)
            move-=.85*min(0.,dot(move,unit))*unit
        old=self.magnetic
        self.magnetic+=limit(move,1.5)
        delta=self.magnetic-old
        reverse=(not changed and abs(delta)>.25 and abs(self.prev_step)>.25 and
                 dot(delta,self.prev_step)<-.5*abs(delta)*abs(self.prev_step))
        allowed=abs(step)>.15 and dot(step,delta)>.5*abs(step)*abs(delta)
        aim=self.magnetic-.7*delta if reverse and not allowed else self.magnetic
        self.prev_step=delta
        self.screen+=limit(aim-self.screen,1.5)
        return self.screen
