"""Fuse several site map hypotheses with the previous conservative display."""
from collections import deque
import numpy as np
from route_transfer.online import dot, cap


def clip(x):
    return max(0.,min(1.,x))


def vector(row):
    return complex(*row[:2])


class Support:
    """Recent agreement between proposed locations and independent inertial changes."""
    def __init__(self):
        self.buffer=deque(maxlen=16)
        self.floor=None
        self.path=0j
        self.vertical=0.
        self.active=0.

    def tick(self,base,z,w,step,age,rise,strength):
        a=vector(base)
        f=base[2]
        if f!=self.floor:
            self.buffer.clear()
            if self.floor is not None:
                self.vertical=1.
            self.floor=f
        self.path+=step
        self.vertical=max(rise,self.vertical*.96)
        self.active=max(.88*self.active,clip(strength/.25))
        self.buffer.append((a-self.path,z[0]-self.path,w[0]))
        old,right,_=self.buffer[0]
        mean=sum(r[2] for r in self.buffer)/len(self.buffer)
        extent=abs(z[0]-a)
        prior_motion=abs(a-self.path-old)
        filter_motion=abs(z[0]-self.path-right)
        recent=clip((age-4.)/24.)
        d=clip(extent/20.)
        return np.array([1.,recent,mean,w[0]-w[1],w[0],d,self.vertical,self.active,
                    clip(prior_motion/12.),clip(filter_motion/12.),mean*recent,d*recent,
                    clip((age-25.)/60.)])


def fit(x,y):
    # Regression targets are differences in bounded proximity scores.
    if (x.ndim!=2 or x.shape!=(len(y),13) or len(y)<100 or
        not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(abs(y)>1.)):
        raise ValueError('Bad preference examples')
    ridge=np.diag([2.]+[9.]*12)
    return np.linalg.solve(x.T@x+ridge,x.T@y)


def proportion(x,kind,coef):
    freshness=x[1]
    mass=clip(.25+1.4*x[2]+.5*x[3])
    if kind=='cloud':
        return 1.
    if kind=='mix':
        return (.25+.6*freshness)*mass
    if kind=='off':
        return freshness*mass
    if kind=='trained':
        return (.35+.65*freshness)*clip(.45+4.*(x@coef))
    raise ValueError('Unknown blend')


class Display:
    def __init__(self,kind,coef):
        self.kind=kind
        self.coef=coef
        self.last=None
        self.move=0j
        self.blend=0.

    def tick(self,base,pos,step,features):
        a=vector(base)
        if self.last is None:
            self.last=a
            return tuple(base)
        target=proportion(features,self.kind,self.coef)
        self.blend+=float(cap(target-self.blend,.14))
        desired=a+self.blend*(pos-a)
        residual=desired-self.last-step
        shift=step+cap(.38*residual,.91)
        if (abs(self.move)>.25 and dot(self.move,shift)<-.50*abs(shift)*abs(self.move) and
                (abs(step)<.1 or dot(shift,step)<.5*abs(shift)*abs(step))):
            shift=cap(shift,.24)
        self.move=cap(shift,1.5)
        self.last+=self.move
        return self.last.real,self.last.imag,base[2]


def features(base,age,peaks,obs,weight):
    z,w,step=peaks
    state=Support()
    rows=zip(base,z,w,step,age,obs['rise'],weight,strict=True)
    return np.array([state.tick(*args) for args in rows])


def render(base,peaks,x,coef):
    z,w,step=peaks
    views={'prior':base}
    for kind in ('cloud','mix','off','trained'):
        state=Display(kind,coef)
        rows=zip(base,z[:,0],step,x,strict=True)
        views[kind]=np.array([state.tick(*r) for r in rows])
    return views
