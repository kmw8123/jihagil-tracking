"""Causal consensus over distinct field observations, expressed at the current tick."""
import numpy as np
from route_transfer.online import cap


def clusters(z,p,cost):
    """Retain up to four distinct modes per 0.5 s tick. Never average across a gap."""
    if (z.shape!=p.shape or p.shape!=cost.shape or p.ndim!=2 or not p.shape[1] or
        not all(np.isfinite(x).all() for x in (z,p,cost))):
        raise ValueError('Mismatched candidate arrays')
    out = np.zeros((len(z),4),complex)
    power = np.zeros(out.shape)
    for s in range(0,len(z),256):
        g = slice(s,s+256)
        points = z[g]
        similarity = p[g]*np.exp(-.9*cost[g])
        same = np.exp(-.5*(abs(points[:,:,None]-points[:,None,:])/3.75)**2)
        weight = similarity**2
        mass = np.einsum('ijk,ik->ij',same,weight)/weight.sum(1,keepdims=True).clip(1.e-9)
        # Both absolute confidence and relative concentration count. When the
        # available floors have little overlap, raw scores are often small.
        strength = mass**.55*np.sqrt(similarity)
        ix = np.arange(len(points))
        for k in range(4):
            j = strength.argmax(1)
            power[g,k] = strength[ix,j]
            local = same[ix,j]*weight
            out[g,k] = (local*points).sum(1)/local.sum(1).clip(1.e-9)
            strength[abs(points-out[g,k,None])<5.] = 0.
    return out,power


def consensus(hyp,mass,levels,v):
    # Use only past and current sensor time. A group of overlapping
    # windows is one piece of evidence, not independent confirmations.
    n = len(v)
    if not n or hyp.shape!=(n,4) or mass.shape!=hyp.shape or levels.shape!=(n,):
        raise ValueError('Invalid motion clock')
    k = np.arange(n)
    since = np.maximum.accumulate(np.where(np.r_[True,np.diff(levels)!=0],k,0))
    path = np.cumsum(v)
    arc = np.cumsum(abs(v))
    loc = np.zeros(n,complex)
    confidence = np.zeros(n)
    for a in range(0,n,128):
        b = min(n,a+128)
        i = k[a:b,None]
        j = i-np.arange(0,20,2)
        valid = j>=since[i]
        j = j.clip(0)
        # Register candidate centres in a frame moving with the IMU.
        centres = (hyp[j]+(path[i]-path[j])[:,:,None]).reshape(b-a,-1)
        weights = mass[j]**1.65*valid[:,:,None]*np.exp((j-i)[:,:,None]/17.)
        distance = arc[i]-arc[j]
        weights *= (1./(1.+(distance/13.)**2))[:,:,None]
        weights = weights.reshape(b-a,-1)
        d = abs(centres[:,:,None]-centres[:,None,:])
        similarity = np.exp(-.5*(d/4.)**2)
        support = np.einsum('ijk,ik->ij',similarity,weights)
        support[weights<.002] = 0.
        ids = np.arange(b-a)
        idx = support.argmax(1)
        kernel = weights*similarity[ids,idx]
        total = kernel.sum(1)
        loc[a:b] = (kernel*centres).sum(1)/total.clip(1.e-8)
        by_time = kernel.reshape(b-a,-1,4).sum(2)
        covered = ((by_time>.01)&(distance>=2.)).sum(1)
        recent = by_time[:,:3].sum(1)
        certainty = total/(.35+weights.sum(1))
        confidence[a:b] = np.clip(1.45*certainty,0.,1.)*np.clip(covered/3.,0.,1.)*np.clip(recent/.18,0.,1.)
    return loc,confidence


class Blend:
    def __init__(self):
        self.last = self.fix = self.floor = None
        self.power = 0.

    def step(self,row,age,step,anchor,weight):
        out = np.array(row,copy=True)
        if not np.isfinite(row).all():
            self.__init__()
            return out
        base = complex(*row[:2])
        if self.floor!=row[2]:
            self.fix = None
            self.floor = row[2]
            self.power = 0.
        stale = min(1.,age/18.)
        if self.fix is not None:
            self.fix += step
        self.power *= .968
        # Large prior errors are possible with no recent signal, but repeated
        # inconsistent modes must not drag the marker through the building.
        weight /= 1.+(abs(anchor-base)/(9.+26.*stale))**2
        if weight>.12:
            if self.fix is None or abs(anchor-self.fix)>9.:
                if weight>self.power+.09:
                    self.fix,self.power = anchor,.55*weight
            else:
                self.fix += cap((anchor-self.fix)*.34,1.3)
                self.power = .70*self.power+.30*weight
        target = base
        if self.fix is not None:
            gain = min(1.,max(0.,(self.power-.08)/.48))
            target += (.58+.42*stale)*gain*cap(self.fix-base,10.+20.*stale)
        if self.last is None:
            self.last = base
        else:
            predicted = self.last+cap(step,1.5)
            self.last += cap(predicted+cap(.27*(target-predicted),1.05)-self.last,1.5)
        out[:2] = self.last.real,self.last.imag
        return out


def render(view,age,velocity,loc,confidence):
    state = Blend()
    return np.asarray([state.step(*row) for row in zip(view,age,velocity,loc,confidence,strict=True)])
