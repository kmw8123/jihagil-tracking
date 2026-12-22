"""Streaming display correction, with no dependency on stored locations or labels."""
from collections import deque
from math import isfinite

CONFIG={'research':(.70,12,5.,.45),'phone':(.80,6,35.,.90),'external':(.50,6,35.,.90)}
POLICY={'research':'target','phone':'drift','external':'turn'}


def dot(a,b):
    return (a*b.conjugate()).real


def cap(v,b):
    return v*min(1.,b/max(abs(v),1.e-8))


def fit(history):
    # Newest first, with all points in the common dead-reckoning frame.
    proposals=[]
    best=None
    for z,q in history[0]:
        total=0.
        center=0j
        count=0
        for dt,old in enumerate(history):
            w=0.
            point=0j
            score=0.
            for p,t in old:
                distance=abs(z-p)
                if distance>3.:
                    continue
                a=(1.-distance**2/16.)*t**2
                if a>w:
                    w,point,score=a,p,t
            w*=.9**dt
            if score>=.4 and w>0.:
                count+=1
            total+=w
            center+=w*point
        entry=total*q,center/max(total,1.e-9),q
        proposals.append(entry)
        if count>=3 and (best is None or entry[0]>best[0]):
            best=entry
    if best is None:
        return None
    mass,c,quality=best
    rival=max((value for value,p,_ in proposals if abs(c-p)>=6.),default=0.)
    return (c,quality) if mass>1.25*rival else None


class Tracker:
    """Pass one tick every 500 ms. First tick and subsequent even ticks accept up to 8 pairs.

    update(position, floor, displacement, candidates) uses complex metre coordinates
    and a sequence of (complex_position, score) pairs. Empty means no evidence.
    For missing input set position and floor to None. Do not skip clock ticks.
    """
    def __init__(self,mode):
        if mode not in CONFIG:
            raise ValueError('Unknown sensor profile')
        self.mode=mode
        self.reset()

    def clear(self):
        self.moves=deque(maxlen=7)
        self.grid=deque(maxlen=13)
        self.level=None
        self.anchor=0j
        self.correction=0j
        self.previous=0j
        self.sync=None

    def reset(self):
        self.clear()
        self.origin=0j
        self.time=-1
        self.last=None
        self.filtered=self.screen=0j
        self.used=False

    def direction(self,v):
        x,u,travel=self.moves[-1]
        old,prev,_=self.moves[0]
        divergence=abs(x-old-(u-prev))
        trust=.5+.5*min(1.,max(0.,(divergence-1.)/3.))
        axis=0j
        if len(self.moves)>=5:
            pos,p,dist=self.moves[-5]
            direction=u-p
            if travel-dist>1. and abs(direction)>.85*(travel-dist) and abs(v)>.15:
                if all(dot(direction,q)>.7*abs(direction)*abs(q)
                       for q in (x-pos,u-self.moves[-3][1],v)):
                    axis=direction/abs(direction)
        return axis,trust

    def update(self,position,level,step,candidates=()):
        pairs=tuple((complex(z),float(q)) for z,q in candidates)
        step=complex(step)
        i=self.time+1
        if (len(pairs)>8 or (i%2 and pairs) or not isfinite(abs(step)) or
                any(not isfinite(abs(z)) or not 0.<=q<=1. for z,q in pairs)):
            raise ValueError('Invalid displacement, candidate or clock')
        if (position is None)!=(level is None) or (position is not None and
                not (isfinite(abs(position)) and isfinite(level))):
            raise ValueError('Incomplete or nonfinite position')
        self.time=i
        self.origin+=step
        self.used=False
        if position is None:
            self.clear()
            return None
        x=complex(position)
        changed=level!=self.level
        if changed:
            self.clear()
            self.level=level
        distance=(self.moves[-1][2] if self.moves else 0.)+abs(step)
        self.moves.append((x,self.origin,distance))
        threshold,hold,limit,blend=CONFIG[self.mode]
        if i%2==0:
            self.grid.appendleft(tuple((z-self.origin,q) for z,q in pairs if q>0.))
            result=fit(self.grid)
            if result is not None and not changed:
                anchor,quality=result
                if quality>=threshold and (self.mode!='research' or abs(anchor+self.origin-x)<=18.):
                    self.anchor=anchor
                    self.used=True
                    self.sync=i
        if self.last is None:
            self.last=i
            self.screen=self.filtered=x
            return x
        axis,trust=self.direction(step)
        target=0j
        if self.sync is not None:
            factor=min(1.,max(0.,2.-(i-self.sync)/(hold*2.)))
            target=cap(self.anchor+self.origin-x,limit)*blend*factor
        if self.mode=='research':
            target-=.85*min(0.,dot(target,axis))*axis
        if self.mode=='phone':
            target*=trust
        self.correction+=cap(.30*(target-self.correction),1.15)
        bound=1.5*(i-self.last)
        self.filtered+=cap(x+self.correction-self.filtered,bound)
        move=self.filtered-self.screen
        if self.mode!='external':
            move-=.85*min(0.,dot(axis,move))*axis
        if (abs(move)>.25 and abs(self.previous)>.25 and
                dot(move,self.previous)<-.5*abs(move)*abs(self.previous) and
                not (abs(step)>.15 and dot(move,step)>.5*abs(move)*abs(step))):
            move*=.30
        self.previous=cap(move,bound)
        self.screen+=self.previous
        self.last=i
        return self.screen
