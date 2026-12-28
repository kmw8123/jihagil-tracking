"""Prefix-clonable reproduction of motion_fix.fusion and interactions.dual."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS',
          'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from copy import copy
import numpy as np
from ..motion_fix.train import course

KINDS=('gps','radio','stairs')


def inconsistent(old,width,travel,slope,fix):
    if old is None:return False
    place,s=old
    prior=np.hypot(s,slope*travel)
    return width>prior and abs(fix-place)>np.hypot(prior,width)


class Branch:
    def __init__(self,start):
        self.level=start
        self.pt=self.shown=0j
        self.sigma=.5
        self.since=0.
        self.last={}
        self.anchor=None

    def clone(self):
        b=copy(self)
        b.last=self.last.copy()
        return b

    def advance(self,c,full,guard,omit):
        tm,step,fl,levels,slope,gps,radio,stairs,pressure=c
        prev=self.level
        if fl in levels:self.level=fl
        self.pt+=step
        self.since+=abs(step)
        if self.anchor is not None:self.anchor=(self.anchor[0]+step,self.anchor[1])
        choices=[]
        if full and gps is not None:choices.append(('gps',*gps))
        if radio is not None and radio[1]==self.level:choices.append(('radio',radio[0],radio[2]))
        radius=np.hypot(self.sigma,slope*self.since)
        if stairs and abs(self.level-prev)==1 and pressure:
            a=stairs.get(prev,{})
            b=stairs.get(self.level,{})
            pts=[]
            for key in sorted(a.keys()&b.keys()):
                gap=min(abs(self.pt-a[key]),abs(self.pt-b[key]))
                if gap<=min(18.,max(6.,2.*radius)):pts.append((gap,b[key]))
            pts.sort(key=lambda v:v[0])
            if pts and (len(pts)==1 or pts[1][0]>pts[0][0]+5.):
                choices.append(('stairs',pts[0][1],4.))
        chosen=None
        blocked=[]
        for kind,z,w in sorted(choices,key=lambda v:v[2]):
            if kind==omit or tm-self.last.get(kind,-np.inf)<3.:continue
            diff=z-self.pt
            robust=max(1.,abs(diff)/(2.*np.hypot(radius,w)))
            if robust>2.5:continue
            if guard and inconsistent(self.anchor,w,self.since,slope,z):
                blocked.append(kind)
                continue
            gain=radius**2/(radius**2+(w*robust)**2)
            self.pt+=diff*gain
            self.sigma=max(.5,np.sqrt(1.-gain)*radius)
            self.since=0.
            self.last[kind]=tm
            self.anchor=z,w
            chosen=kind
            break
        u=self.pt-self.shown
        self.shown+=u*min(1.,1.5/max(1e-10,abs(u)))
        return chosen,blocked


class Pair:
    def __init__(self,start,guard):
        self.free=Branch(start)
        self.full=Branch(start)
        self.guard=guard
        self.shown=np.zeros(2)
        self.radius=None
        self.acquired=False
        self.length=0.

    def clone(self):
        b=copy(self)
        b.full=self.full.clone()
        b.free=self.free.clone()
        b.shown=self.shown.copy()
        return b

    def advance(self,c,omit=None):
        self.length+=abs(c[1])
        if not np.isfinite(c[2]):return (np.nan,)*3,(),()
        a,sa=self.free.advance(c,False,self.guard,omit)
        b,sb=self.full.advance(c,True,self.guard,omit)
        if b=='gps':self.radius=c[5][1]
        if a is not None:
            self.acquired=True
            self.length=0.
        x,y=self.free.shown,self.full.shown
        base=np.array([x.real,x.imag])
        target=np.array([y.real,y.imag])
        if self.acquired:
            q=(self.length*c[4])**2
            alpha=0. if self.radius is None else q/(q+self.radius**2)
            target=base+alpha*(target-base)
        delta=target-self.shown
        self.shown+=delta*min(1.,1.5/max(1.e-12,np.sqrt(delta[0]**2+delta[1]**2)))
        accepted=tuple(k for k in KINDS if k in (a,b))
        blocked=tuple(k for k in KINDS if k in sa or k in sb)
        return (*self.shown,self.free.level),accepted,blocked


def frames(t,raw,levels,slope,pack,obs,stairs,p):
    (ids,_,pos,r,_),estimated=pack
    active={}
    for j,i in enumerate(ids):
        width=max(3.,r[j],estimated[j])
        if width<=20:active[i]=pos[j],width
    return [(tm,step,raw[i,2] if np.isfinite(raw[i]).all() else np.nan,
             levels,slope,active.get(i),obs[i],stairs,bool(p[i] and p[i+1]))
            for i,(tm,step) in enumerate(zip(t,course(raw),strict=True))]


def play(start,frames,guard=False,intervene=True):
    """Each intervention is a new unmodified prefix with one source suppressed on one tick."""
    state=Pair(start,guard)
    trials=[]
    audit=[]
    out=[]
    for i,frame in enumerate(frames):
        before=state.clone() if intervene else None
        value,kinds,blocks=state.advance(frame)
        out.append(value)
        audit.append((kinds,blocks))
        if intervene:
            for kind in kinds:
                alt=before.clone()
                part=[alt.advance(c,omit=kind if j==0 else None)[0]
                      for j,c in enumerate(frames[i:i+21])]
                trials.append((i,kind,np.array(part)))
    return np.asarray(out),audit,trials
