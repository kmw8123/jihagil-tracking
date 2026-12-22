"""Summarize path agreement, displacement and divergence without place or time identifiers."""
import numpy as np
from signal_sequence.early import before


def xy(s):
    return s[:,0]+1j*s[:,1]


def frame(s,v,r):
    n=len(v)
    i=r['ticks']
    if (len(s)!=n or not np.array_equal(i,np.arange(0,n,2)) or not np.isfinite(v).all()
            or len(i)!=len(r['z'])):
        raise ValueError('Clocks disagree')
    start=before(s[:,2])
    f=s[i,2]
    z=r['z']
    u=np.cumsum(v)
    arc=np.cumsum(abs(v))
    base=xy(s)
    live=np.isfinite(s).all(1)
    base=np.where(live,base,0j)
    center=base[i,None]
    score=r['score']
    ok=(score>0)&live[i,None]
    peak=score[:,:1]
    gap=peak-score
    weight=np.exp(-gap/4.)*ok
    offset=z-center
    cols=[score,gap,score/peak.clip(1.),r['error'],r['instant'],r['reverse'],r['mag'],r['wifi'],
          r['ble'],r['direction'],abs(offset),np.broadcast_to(np.arange(z.shape[1]),z.shape)]
    same=abs(z[:,:,None]-z[:,None])
    to_ref=abs(offset)
    def local(a,d,valid,scores,w):
        for radius in (3.,6.):
            near=(a<=radius)&valid[:,None]
            cols.extend([np.sum(near,2),np.sum(near*w[:,None],2),
                         np.max(near*scores[:,None],2),np.max((d<=radius)*scores,1)[:,None]])
    local(same,to_ref,ok,score,weight)
    def past(lag):
        j=np.maximum(0,np.arange(len(i))-lag)
        a=i[j]
        legal=(a>=start[i])&(i-a==lag*2)
        return j,a,legal
    bin_count=np.r_[0,np.cumsum(r['fresh'])]
    last=np.maximum.accumulate(np.where(r['fresh'],i,-200))
    cols.extend([np.minimum(i-start[i],120)[:,None],np.where(last>=start[i],i-last,200)[:,None]])
    for lag in (2,5,10,20):
        j,a,valid=past(lag)
        m=u[i]-u[a]
        drift=base[i]-base[a]-m
        delta=arc[i]-arc[a]
        cols.extend([valid[:,None],(valid*abs(drift))[:,None],(valid*delta)[:,None],
                     (valid*abs(m))[:,None],(valid*(bin_count[1:]-bin_count[j+1]))[:,None],
                     abs(offset+drift[:,None])*valid[:,None],
                     (offset*m[:,None].conj()).real*valid[:,None]/np.maximum(.5,abs(m[:,None])*abs(offset)),
                     ((offset+drift[:,None])*m[:,None].conj()).real*valid[:,None]])
        projected=z[j]+m[:,None]
        dist=abs(z[:,:,None]-projected[:,None])
        allowed=valid[:,None]&ok[j]
        close=np.exp(-.5*(dist/4.)**2)*allowed[:,None]
        cols.extend([(close*weight[j,None]).sum(2),(close*score[j,None]).max(2),
                     (np.exp(-.5*(abs(center-projected)/4.)**2)*score[j]*allowed).max(1)[:,None],
                     abs(z-projected[:,:1])*allowed[:,:1]])
    a=np.stack(np.broadcast_arrays(*cols),axis=-1).astype('f4')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite path evidence')
    return np.round(a,4),ok


def expand(s,v,r,value):
    # Advance an accepted 1 s observation to the next half-second without looking ahead.
    i=np.arange(len(v))
    k=i//2
    valid=(k*2>=before(s[:,2]))
    disp=np.cumsum(v)
    delta=disp-disp[2*k]
    z=r['z'][k]+delta[:,None]
    return dict(z=z,valid=valid[:,None]&(r['score'][k]>0),
                score=value[k]*valid[:,None],radio=r['fresh'][k]&valid&(i%2==0))
