"""Keep a joint position and heading distribution across radio callbacks."""
import numpy as np
from aihub71420.glide import cap


def scatter(rng,n):
    return rng.standard_normal(n)+1j*rng.standard_normal(n)


def resample(p,u):
    return np.searchsorted(np.cumsum(p),(np.arange(len(p))+u)/len(p)).clip(max=len(p)-1)


def visual(p,z):
    # Avoid averaging two distant wings of the building.
    mid=p@z
    for r in (7.,4.):
        w=p/(1.+(abs(z-mid)/r)**2)
        mid=w@z/w.sum()
    return mid,np.sum(p[abs(z-mid)<5.])


class Bank:
    def __init__(self,origin,n=288,seed=714244):
        self.rng=np.random.default_rng(seed)
        self.n=n
        self.center=origin
        self.floor=None
        self.start(origin)

    def start(self,center):
        n=self.n
        self.z=center+(1.8 if self.floor is not None else .45)*scatter(self.rng,n)
        self.heading=np.exp(2j*np.pi*np.arange(n)/n)
        self.p=np.full(n,1./n)
        self.age=100
        self.last=None

    def step(self,level,arc,points,power,layer):
        if self.floor is not None and self.floor!=level:
            self.start(self.center)
        self.floor=level
        rng=self.rng
        n=self.n
        prev=self.center
        self.heading*=np.exp(.078j*rng.standard_normal(n))
        self.z+=self.heading*arc*(1.+.11*rng.standard_normal(n))+.14*scatter(rng,n)
        self.age+=1
        mass=power.sum()
        fresh=mass>.06 and (self.last is None or np.max(abs(power-self.last))>1.e-7)
        self.last=power.copy()
        if fresh:
            self.age=0
            h=min(14,len(power))
            order=np.argpartition(-power,h-1)[:h]
            a=points[order]
            w=power[order]
            w=w/w.sum()
            # Fractional replacement allows a new mode to form when estimates diverge.
            k=n//18
            idx=rng.choice(n,k,replace=False)
            ix=np.searchsorted(np.cumsum(w),rng.random(k)).clip(max=h-1)
            self.z[idx]=a[ix]+1.65*scatter(rng,k)
            self.heading[idx]=np.exp(2j*np.pi*rng.random(k))
            self.p[idx]=.4/n
            dist=abs(self.z[:,None]-a)
            score=np.exp(-.5*(dist/3.2)**2)@w
            self.p*=(.025+score)**(.52*min(1.,mass/.35))
        if layer is not None:
            raw,_,_,ok=layer.at(self.z)
            self.p*=np.exp(-.16*np.where(ok,np.minimum(abs(self.z-raw),1.5),0.))
        self.p/=self.p.sum()
        mid,mass=visual(self.p,self.z)
        disp=(self.p@self.heading)*arc
        self.center=mid
        if self.p@self.p>1.8/n:
            idx=resample(self.p,rng.random())
            self.z=self.z[idx]+.28*scatter(rng,n)
            self.heading=self.heading[idx]*np.exp(.10j*rng.standard_normal(n))
            self.p.fill(1./n)
        return mid,disp,mass,self.age


def propose(origin,f,r,layers):
    bank=Bank(origin)
    xy=r['pts'][:,0]+1j*r['pts'][:,1]
    level=r['pts'][:,2]
    out=[]
    for i,a in enumerate(f):
        m=r['p'][i]*(level==a)
        out.append(bank.step(a,r['arc'][i] if i else 0j,xy,m,layers.get(a)))
    return tuple(np.asarray(a) for a in zip(*out))


def render(s,info,absent):
    z,delta,mass,age=info
    vessel=s.copy()
    pos=complex(*s[0,:2])
    for i in range(1,len(s)):
        current=complex(*s[i,:2])
        if absent is None:
            goal=pos+delta[i]+.42*(z[i]-pos-delta[i])
        elif absent[i] and mass[i]>.5 and age[i]<=12:
            goal=current+.7*cap(z[i]-current,9.)
        else:
            goal=current
        pos+=cap(goal-pos,1.5)
        vessel[i,:2]=pos.real,pos.imag
    return vessel
