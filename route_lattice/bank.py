"""Retain separate alternatives across time and arbitrate before the rate-limited display."""
import numpy as np

KEYS=('instant','memory','near','redirect','blended')


class Tracker:
    """A fresh branch may relocalize. Previous mass follows measured pedestrian motion."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.level=None
        self.z=np.empty(0,complex)
        self.mass=np.empty(0,float)
        self.last=None
        self.streak=0

    def step(self,level,v,base,z,w):
        z=np.asarray(z,complex)
        w=np.asarray(w,float)
        if (z.ndim!=1 or z.shape!=w.shape or len(z)>12 or not np.isfinite(v)
                or not np.isfinite(z).all() or not np.isfinite(w).all() or (w<0.).any()):
            raise ValueError('Unexpected branches')
        if not np.isfinite(level) or not w.any():
            self.clear()
            return (base,)*len(KEYS)+(0.,0)
        if not np.isfinite(base) or abs(w.sum()-1.)>1.e-4:raise ValueError('Unnormalized input')
        if self.level!=level:self.clear()
        self.level=level
        # Priors only temper the current-frame scores because consecutive 30 s windows overlap.
        if len(self.mass):
            dist=abs(z[:,None]-(self.z+v))
            compat=np.exp(-.5*(dist/3.)**2)@self.mass
            posterior=w*(.10+compat)**.65
            posterior/=posterior.sum()
        else:posterior=w/w.sum()
        self.z=z.copy()
        self.mass=posterior
        span=abs(z[:,None]-z)
        kernel=np.exp(-.5*(span/3.)**2)
        def peak(weight):
            votes=kernel@weight
            k=np.argmax(np.where(w>0.,votes,-1.))
            return (kernel[k]*weight)@z/max(1.e-12,votes[k]),votes[k]
        instant,_=peak(w)
        memory,conf=peak(posterior)
        if self.last is None or abs(memory-self.last-v)>3.5:self.streak=0
        self.streak+=1
        self.last=memory
        close=abs(memory-base)<=5.
        trusted=conf>.70 and self.streak>=4
        near=base+.4*(memory-base) if close else base
        redirect=memory if not close and trusted else base
        blended=near if close else redirect
        return instant,memory,near,redirect,blended,conf,self.streak


def proposals(d,q):
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    tracker=Tracker()
    args=zip(level,d['active'],d['z'],q['z'],q['w'],strict=True)
    out=list(zip(*(tracker.step(*a) for a in args)))
    return {k:np.asarray(b) for k,b in zip((*KEYS,'conf','streak'),out,strict=True)}
