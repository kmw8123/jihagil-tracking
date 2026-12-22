"""Online site-local particle filter over position, yaw, residual yaw rate and stride."""
from collections import deque
import cv2
import numpy as np
from . import terrain

N=1024
ROOM=105
SPAN=2*ROOM+1
TWO_PI=2.*np.pi


def unit(z):
    return z/abs(z) if abs(z)>1.e-9 else 0j


def scores(points,z,scale):
    return 1./(1.+(abs(points-z)/scale)**2)


def peaks(pos,w):
    # Pick nearby mass, not an average of two separated wings.
    x=np.rint(pos.real+ROOM).astype('i').clip(0,SPAN-1)
    y=np.rint(pos.imag+ROOM).astype('i').clip(0,SPAN-1)
    hist=np.bincount(y*SPAN+x,weights=w,minlength=SPAN**2).reshape(SPAN,SPAN)
    sm=cv2.GaussianBlur(np.float32(hist),(17,17),2.55,borderType=cv2.BORDER_CONSTANT)
    loc=np.empty(3,complex)
    mass=np.empty(3)
    for j in range(3):
        _,v,_,idx=cv2.minMaxLoc(sm)
        centre=complex(*idx)-ROOM*(1+1j)
        dist=abs(pos-centre)
        q=w*np.square(np.maximum(0.,1.-np.square(dist/7.5)))
        mass[j]=q.sum() if v>0 else 0.
        loc[j]=np.dot(pos,q)/max(1.e-12,mass[j]) if mass[j]>0 else 0j
        cv2.circle(sm,idx,8,0.,-1)
    return loc,mass


class CoreHistory:
    def __init__(self):
        self.history=deque(maxlen=49)
        self.floor=None

    def tick(self,level,pressure,base,gps):
        changed=self.floor is not None and self.floor!=level
        direction=np.sign(level-self.floor) if changed else 0.
        self.floor=level
        fix=complex(*gps[:2]) if 0<gps[2]<30 and np.isfinite(gps).all() else None
        self.history.append((pressure,base,fix))
        if not changed:
            return None
        records=list(self.history)
        points=[x[2] for x in records[-40:] if x[2] is not None]
        if points:
            return complex(np.median(np.real(points)),np.median(np.imag(points))),True
        valid=[(p,z) for p,z,_ in records if np.isfinite(p) and p>0.]
        # Up -> highest pressure at the bottom. Down -> lowest pressure.
        best=max(valid,key=lambda pair:direction*pair[0])[1] if valid else base
        return best,False


class Cloud:
    """All particle positions use metres relative to the local drawing centre."""
    def __init__(self,geo,launch,plan,seed=4511):
        self.rng=rng=np.random.default_rng(seed)
        self.geo=geo
        self.plan=plan
        self.k=0
        self.pos=np.full(N,launch-geo.centre)+self.noise(1.,N)
        self.heading=np.linspace(-np.pi,np.pi,N,endpoint=False)
        self.rate=rng.normal(0.,.004,N)
        self.factor=rng.normal(1.,.07,N)
        self.w=np.full(N,1./N)
        self.core=CoreHistory()
        self.lastturn=0.
        self.slow=0.
        self.cores=geo.cores-geo.centre
        self.hold=0
        self.gps_wait=0
        self.prev=None

    def noise(self,r,n):
        return r*(self.rng.standard_normal(n)+1j*self.rng.standard_normal(n))

    def spawn(self,points,p,scale,amount,course):
        if amount<=0 or p.sum()<1.e-9:
            return
        # Keep the inferred course of most hypotheses when correcting location.
        count=max(1,int(N*amount))
        ix=self.rng.choice(N,size=count,replace=False)
        j=self.rng.choice(len(p),size=count,p=p/p.sum())
        self.pos[ix]=points[j]+self.noise(scale,count)
        if abs(course)>0:
            sub=ix[:count//2]
            self.heading[sub]=np.angle(course)+self.rng.normal(0.,.36,len(sub))
        self.w[ix]=1./N
        self.w/=self.w.sum()

    def passage(self,history,course):
        if not len(self.cores):
            return
        centre,gps=history
        centre-=self.geo.centre
        # Weak recognition of any observed shaft. Diversify the entry hypotheses.
        d=np.min(abs(self.pos[:,None]-self.cores),axis=1)
        self.w*=.02+1./(1.+(d/5.)**4)
        self.w/=self.w.sum()
        r=abs(self.cores-centre)
        plausible=1./(1.+(r/(13. if gps else 19.))**4)
        self.spawn(self.cores,plausible,2.2,.42 if gps else .23,course)
        self.hold=18

    def resample(self):
        if self.w@self.w<2.15/N:
            return
        ix=np.searchsorted(np.cumsum(self.w),(np.arange(N)+self.rng.random())/N).clip(max=N-1)
        self.pos=self.pos[ix]+self.noise(.22,N)
        self.heading=self.heading[ix]+self.rng.normal(0.,.047,N)
        self.factor=(self.factor[ix]+self.rng.normal(0.,.021,N)).clip(.72,1.32)
        self.rate=(self.rate[ix]+self.rng.normal(0.,.0009,N)).clip(-.014,.014)
        self.w.fill(1./N)

    def tick(self,base,age,step,turn,course,confidence,rise,pressure,gps,anchor,strength,wifi,weights):
        f=base[2]
        if (f not in range(4) or not np.isfinite(base).all() or np.isnan(age) or age<0.
                or not all(np.isfinite(x) for x in (step,turn,course,anchor))
                or not 0.<=confidence<=1. or not 0.<=rise<=1. or not 0.<=strength<=1.
                or abs(step)>2.5 or weights.min()<0 or not np.isfinite(weights).all()
                or not np.isfinite(wifi).all() or (age>0 and (wifi.any() or weights.any()))):
            raise ValueError('Invalid or censored frame')
        a=complex(*base[:2])
        passage=self.core.tick(int(f),pressure,a,gps)
        baseline=a-self.geo.centre
        self.hold=max(0,self.hold-1)
        if passage is not None:
            self.passage(passage,course)
        rng=self.rng
        power=abs(step)
        self.rate=.996*self.rate+rng.normal(0.,.00036,N)
        self.factor=.995*self.factor+.005+rng.normal(0.,.006,N)
        self.heading+=.5*(turn+self.lastturn)+self.rate+rng.normal(0.,.019+.033*min(abs(turn),1.),N)
        self.lastturn=turn
        direction=np.cos(self.heading)+1j*np.sin(self.heading)
        self.slow=max(.89*self.slow,rise)
        distance=power*(.62 if self.hold and self.slow>.35 else 1.)
        self.pos+=distance*self.factor*direction+self.noise(.026+.115*power,N)
        rotation=self.geo.angle
        # Bounded influence for locally disturbed compass and clock gaps.
        logw=np.zeros(N)
        if course!=0j:
            diff=1.-(direction*unit(course).conjugate()).real
            logw-=(.11+.25*confidence)*np.log1p(8.*diff.clip(0.))
        axis=direction*rotation
        coherence=np.square(axis.real**2-axis.imag**2)
        logw+=.095*distance*(coherence+.42*(2.*coherence-1.)**2)
        if self.plan is not None:
            strength_map=(.045 if self.hold else .43)*(1.-.88*self.slow)*min(.8,distance)
            logw+=strength_map*terrain.at(self.plan,int(f),self.pos*rotation)
        # Add a weak radial likelihood for GPS. Never treat it as a ground truth.
        self.gps_wait-=1
        if 0<gps[2]<30 and self.gps_wait<=0 and np.isfinite(gps).all():
            fix=complex(*gps[:2])-self.geo.centre
            logw+=.78*scores(self.pos,fix,max(9.,gps[2]))
            self.gps_wait=8
        stale=min(1.,max(0.,(age-4.)/18.))
        logw+=(.028+.095*(1.-stale))*scores(self.pos,baseline,6.)
        self.w*=np.exp(logw)
        self.w/=self.w.sum()
        if self.k%4==0:
            self.spawn(np.array([baseline]),np.ones(1),2.8,.014+.044*(1.-stale),course)
        if weights.sum()>.1:
            rel=weights**1.4
            points=wifi-self.geo.centre
            effective=min(1.,weights.sum())
            self.spawn(points,rel,2.5,.07*effective,course)
            factor=np.zeros(N)
            for w,z in zip(rel/rel.sum(),points,strict=True):
                if w>.015:
                    factor+=w*scores(self.pos,z,4.2)**2
            self.w*=1.+8.*effective*factor
        if self.k%2==0 and strength>.05:
            z=anchor-self.geo.centre
            q=min(1.,strength/.4)
            self.spawn(np.array([z]),np.ones(1),1.8,.042*q,course)
            self.w*=1.+2.2*q*scores(self.pos,z,3.5)**2
        self.w/=self.w.sum()
        pos,conf=peaks(self.pos,self.w)
        self.resample()
        self.k+=1
        return pos+self.geo.centre,conf
