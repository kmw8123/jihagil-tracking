"""Causal multi-hypothesis propagation with a soft floor map and local relocalization."""
import numpy as np
from motion_bank.model import map_gap


class Bank:
    """Observation likelihoods are scores, not calibrated probabilities."""
    def __init__(self,points,index,*,size=10):
        self.pts=np.array(points,float,copy=True)
        if self.pts.ndim!=2 or self.pts.shape[1]!=3 or not len(points) or not np.isfinite(self.pts).all():
            raise ValueError('Bad survey')
        self.coords=self.pts[:,0]+1j*self.pts[:,1]
        self.index=index
        if not 1<=size<=32:raise ValueError('Capacity')
        self.size=size
        self.clear()

    def clear(self):
        self.loc=np.empty(0,complex)
        self.cost=np.empty(0)
        self.age=np.empty(0,int)
        self.level=None
        self.last=None
        self.gap=0
        self.support=0.

    def advance(self,state,v,p,proposal):
        a=np.asarray(state,float)
        if a.shape!=(3,) or not np.isfinite(v) or p.shape!=self.coords.shape or not np.isfinite(p).all() or np.any(p<0):
            raise ValueError('Ill-formed tick')
        if not np.isfinite(a).all():
            self.clear()
            return complex(np.nan),0.,0
        if not np.isfinite(proposal):raise ValueError('No position proposal')
        level=a[2]
        base=complex(a[0],a[1])
        if self.level!=level:
            self.clear()
            self.level=level
        self.loc+=v
        self.gap+=1
        q=np.where(self.pts[:,2]==level,p,0.)
        fresh=self.last is None or np.max(np.abs(q-self.last))>1.e-7
        if not fresh or q.max()<.008:
            if self.gap>8:
                # Expire the track, but never revive an unchanged packet.
                last=self.last
                self.clear()
                self.last,self.level=last,level
                return proposal,0.,0
            return self.result(proposal)
        self.last=q.copy()
        self.gap=0
        j=np.argsort(-q,kind='stable')[:14]
        j=j[q[j]>0.]
        signal=self.coords[j]
        mass=q[j]
        # Older candidates persist even when not in the top cells of this scan.
        candidates=np.concatenate([self.loc,[proposal,base],signal[:7]])
        n=len(self.loc)
        # A new branch is allowed to start away from the previous best.
        if n:
            distance=abs(candidates[n:,None]-self.loc)
            inherit=np.min(self.cost+(distance/2.8)**2,axis=1)
            penalty=np.minimum(inherit,3.)
            penalty[0]=min(penalty[0],1.65)
            penalty[1]=min(penalty[1],2.4)
            old=np.r_[self.cost*.92,penalty]
        else:old=np.r_[0.,.3,np.full(len(candidates)-2,.85)]
        age=np.r_[self.age+1,np.ones(len(candidates)-n,int)]
        # Use a local probability-weighted pull, retaining distinct peaks and outliers.
        dist=abs(candidates[:,None]-signal)
        evidence=mass*np.exp(-.5*(dist/3.8)**2)
        density=evidence.sum(1)
        center=(evidence@signal)/np.maximum(density,1.e-12)
        gain=(.14+.20/np.sqrt(age))*density/(density+.045)
        updated=candidates+gain*(center-candidates)
        if self.index is None:gap=0.
        else:gap=map_gap(self.index,np.array(level),updated)
        prior=np.log1p((abs(updated-base)/12.)**2)
        anchor=np.log1p((abs(updated-proposal)/8.)**2)
        cost=old-.52*np.log(density+.04)+.06*np.minimum(gap,7.)+.04*np.minimum(4.,prior)+.09*np.minimum(4.,anchor)
        # Stable nonmaximum suppression avoids filling all branches with one corridor.
        order=np.argsort(cost,kind='stable')
        close=abs(updated[:,None]-updated)<2.8
        taken=np.zeros(len(cost),bool)
        chosen=[]
        for k in order:
            if taken[k]:continue
            chosen.append(k)
            if len(chosen)==self.size:break
            taken|=close[k]
        self.loc=updated[chosen]
        self.cost=cost[chosen]-cost[chosen[0]]
        self.age=age[chosen]
        self.support=float(density[chosen[0]])
        return self.result(proposal)

    def result(self,prior):
        if not len(self.loc):return prior,0.,0
        # Marginalize within the winning corridor only, never across disconnected peaks.
        dist=abs(self.loc-self.loc[0])
        w=np.exp(-self.cost-.5*(dist/3.)**2)
        z=(w@self.loc)/w.sum()
        other=np.min(self.cost[dist>6.],initial=4.)
        confidence=(1.-np.exp(-other))*min(1.,self.age[0]/5.)*min(1.,self.support/.13)*np.exp(-self.gap/5.)
        return z,confidence,int(self.age[0])


def choose(base,z,conf,age):
    d=z-base
    near=abs(d)<=6.
    # Require persistent support before moving to another branch.
    weight=np.where(near,.5,np.where((conf>=.45)&(age>=5),1.,0.))
    return dict(winner=z,blend=base+weight*d,local=base+np.where(near,.5*d,0.),
                recover=base+np.where(~near&(weight>0),d,0.))


def run(d,index,*,size=10):
    model=Bank(d['pts'],index,size=size)
    z=[];conf=[];age=[]
    for a,v,p,q,take in zip(d['prior'],d['active'],d['p'],d['z'],d['take'],strict=True):
        if take:
            model.clear()
            b,c,l=q,0.,0
        else:b,c,l=model.advance(a,v,p,q)
        z.append(b);conf.append(c);age.append(l)
    return (np.asarray(z),np.asarray(conf),np.asarray(age))
