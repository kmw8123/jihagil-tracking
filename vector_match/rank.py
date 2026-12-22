"""Online coherence of magnetic matches after dead reckoning. No locations from truth."""
import numpy as np
from route_transfer.online import dot, cap


def clip(x):
    return min(1.,max(0.,x))


def rate(net,x):
    x=np.asarray(x)
    valid=x[...,0]>0
    p=np.zeros(valid.shape)
    rows=x[valid]
    if len(rows):
        p[valid]=np.concatenate([net.predict(rows[j:j+512]) for j in range(0,len(rows),512)]).clip(0.,1.)
    return p


class Track:
    """Maximum 25 s of same-level candidate history, one or three drift hypotheses."""
    def __init__(self,rotate=False):
        self.rot=np.exp(1j*np.deg2rad([0.,-20.,20.] if rotate else [0.]))[:,None]
        self.floor=None

    def tick(self,f,step,z,q):
        if not np.isfinite(f) or not np.isfinite(step) or abs(step)>2.5:
            raise ValueError('Invalid step')
        if f!=self.floor:
            self.floor=f
            self.points=np.empty((len(self.rot),0),complex)
            self.w=np.empty(0)
            self.age=np.empty(0)
            self.best=0j
            self.strength=0.
            self.angle=1.+0j
            self.elapsed=0
        d=abs(step)
        self.age+=1
        keep=self.age<=50
        self.points=self.points[:,keep]+self.rot*step
        self.age=self.age[keep]
        self.w=self.w[keep]*np.exp(-.055-d/17.)
        self.best+=self.angle*step
        self.strength*=np.exp(-.029-d/22.)
        self.elapsed+=1
        if not len(self.w) or self.elapsed>50:
            self.strength=0.
        if not np.isfinite(q).all() or np.any(q<0) or np.any(q>1):
            raise ValueError('Invalid score')
        mask=q>.08
        if mask.any():
            z=z[mask]
            q=q[mask]
            if not (np.isfinite(z).all() and np.isfinite(q).all() and np.all(q<=1.)):
                raise ValueError('Invalid candidate')
            # Score each new hypothesis against old matches carried to this tick.
            distance=abs(z[:,None,None]-self.points[None,:,:])
            weights=(1./(1.+(distance/3.1)**2)**2)*self.w
            support=weights.sum(axis=-1)
            scores=(support+.60*q[:,None])*(.30+.70*q[:,None])
            scores[:,1:]*=.91
            j,r=np.unravel_index(scores.argmax(),scores.shape)
            value=scores[j,r]
            margin=value-np.delete(scores,j,axis=0).max(initial=0.)
            strength=clip((value-.42)/2.4)*(.55+.45*clip(margin/.82))
            centre=(z[j]+np.sum(self.points[r]*weights[j,r]))/(1.+support[j,r])
            if strength>self.strength*.85 or (strength>self.strength*.4 and abs(centre-self.best)<4.):
                self.elapsed=0
                self.best=centre
                self.angle=self.rot[r,0]
                self.strength=max(strength,.85*self.strength)
            self.points=np.column_stack([self.points,np.broadcast_to(z,(len(self.rot),len(z)))])
            self.w=np.r_[self.w,q**2]
            self.age=np.r_[self.age,np.zeros(len(q))]
        return self.best if self.strength>0 else 0j,self.strength


def trace(floor,step,z,q,rotate):
    state=Track(rotate)
    pairs=[state.tick(*u) for u in zip(floor,step,z,q,strict=True)]
    p,w=zip(*pairs,strict=True)
    return np.array(p),np.array(w)


def banks(data,net,floor,step):
    x=data['x']
    v=data['z']
    score=rate(net,x)
    scalar=np.clip((data['h'][:,:,0]-.36)/2.35,0.,1.)
    direct=np.clip((x[:,:,0]-.36)/2.35,0.,1.)
    return dict(scalar=trace(floor,step,data['s'],scalar,False),
                vector=trace(floor,step,v,direct,False),
                learned=trace(floor,step,v,score,False),
                rotate=trace(floor,step,v,score,True))


class Display:
    def __init__(self,stale_only=False):
        self.last=self.level=None
        self.step=0j
        self.stale_only=stale_only

    def tick(self,base,age,z,w):
        a=complex(*base[:2])
        f=base[2]
        stale=clip((age-8.)/22.)
        if self.last is None:
            self.last=self.prior=a
        if self.level!=f:
            self.level=f
            w=0.
        distance=abs(z-a)
        scale=stale if self.stale_only else .22+.78*stale
        confidence=clip((w-.10)/.75)
        bound=6.+stale*16.
        blend=scale*confidence*clip(2.-distance/bound)
        target=a+.90*blend*cap(z-a,bound)
        if blend==0 and abs(self.last-self.prior)<1.e-8:
            self.step=a-self.last
            self.last=a
        else:
            change=a-self.prior
            move=change+cap((target-self.last-change)*.35,.65)
            if abs(self.step)>.25 and dot(move,self.step)<-.5*abs(move)*abs(self.step):
                move=cap(move,.24)
            self.step=cap(move,1.5)
            self.last+=self.step
        self.prior=a
        return self.last.real,self.last.imag,f


def render(prior,clock,tracks):
    out={'prior':prior}
    for name,(z,w) in (tracks|{'stale':tracks['rotate']}).items():
        state=Display(name=='stale')
        out[name]=np.array([state.tick(*k) for k in zip(prior,clock,z,w,strict=True)])
    return out
