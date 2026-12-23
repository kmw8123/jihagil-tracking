"""Transport prior proposals by relative displacement. One winner per observed second."""
import numpy as np
from . import K

LAGS=np.arange(0,25,2)
SEEDS=K+1+4


def tracks(a):
    base=a['base']
    n=len(base)
    z,q=a['z'],a['q']
    step=a['v']
    if (base.shape!=(n,3) or n==0 or step.shape!=(n,) or z.shape!=q.shape or z.shape!=(n,K)
            or not np.isfinite(step).all() or not np.isfinite(q).all() or
            not np.isfinite(z[q>0]).all() or (q<0.).any() or (q>1.00001).any()):
        raise ValueError('Invalid trajectory')
    good=np.isfinite(base).all(1)
    x=np.where(good,base[:,0]+1j*base[:,1],0j)
    level=base[:,2]
    reset=np.r_[True,(~good[1:])|(~good[:-1])|(level[1:]!=level[:-1])]
    start=np.maximum.accumulate(np.where(reset,np.arange(n),0))
    return dict(x=x,good=good,start=start,z=np.where(q>0,z,0j),q=q,u=step.cumsum(),d=abs(step).cumsum())


def vote(z,q,seeds,valid):
    # Distance smoothing accounts for accumulated step uncertainty. Sum only one contribution per lag.
    bandwidth=3.+.055*LAGS
    offset=z[:,None,:,:]-seeds[:,:,None,None]
    dist=abs(offset)
    affinity=1./(1.+(dist/bandwidth[None,None,:,None])**2)
    merit=q[:,None,:,:]*affinity
    best=merit.argmax(axis=-1,keepdims=True)
    take=lambda x:np.take_along_axis(x,best,-1)[...,0]
    pick=take(offset)
    strength=take(merit)
    near=(abs(pick)<=5.)&(strength>.025)
    power=strength*near*np.exp(-LAGS/14.)[None,None,:]
    weight=power.sum(2)
    delta=(power*pick).sum(2)/weight.clip(1.e-8)
    scatter=(power*abs(pick-delta[:,:,None])).sum(2)/weight.clip(1.e-8)
    aligned=seeds+delta
    present=near.sum(2)
    span=(near*LAGS).max(2)*.5
    eff=weight/(1.+scatter*.25)
    stats=[weight,eff,scatter,abs(delta),present,span,strength[:,:,0]]
    for sl in (slice(0,3),slice(3,7),slice(7,None)):
        n=valid[:,sl].sum(1)[:,None].clip(1)
        stats.extend((strength[:,:,sl].sum(2)/n,near[:,:,sl].sum(2)/n,
                      strength[:,:,sl].max(2)))
    return aligned,eff,stats


def features(t,index):
    j=np.asarray(index)
    if not np.issubdtype(j.dtype,np.integer) or j.ndim!=1 or np.any(j<0) or np.any(j>=len(t['x'])):
        raise ValueError('Invalid query clock')
    start=t['start'][j]
    a=j[:,None]-LAGS
    valid=(a>=start[:,None])&t['good'][j,None]
    i=np.maximum(a,start[:,None])
    # Last 12 seconds on this floor. Limit accumulated movement to 22m.
    arc=t['d'][j,None]-t['d'][i]
    valid&=arc<=22.
    path=t['u'][j,None]-t['u'][i]
    x=t['x'][j]
    previous=t['x'][i]+path
    pos=t['z'][i]+path[:,:,None]
    q=t['q'][i]*valid[:,:,None]
    # Keep the prior and current eight local peaks, plus persistent hypotheses from earlier times.
    earlier=[2,5,8,12]
    seeds=np.column_stack((x,pos[:,0,:],pos[:,earlier,0]))
    ok=np.column_stack((t['good'][j],q[:,0,:]>0.,q[:,earlier,0]>0.))
    aligned,eff,stats=vote(pos,q,seeds,valid)
    # Never move the first candidate: retaining the unmodified baseline must always be possible.
    points=.35*seeds+.65*aligned
    points[:,0]=x
    delta=points-x[:,None]
    gap=abs(delta)
    score=np.where(ok,eff,-1.)
    rivals=abs(points[:,:,None]-points[:,None,:])>6.
    other=np.max(np.where(rivals,score[:,None,:],0.),axis=2)
    dense=np.broadcast_to
    fields=[*stats,gap,abs(seeds-x[:,None]),abs(points-pos[:,0,:1])*(q[:,0,:1]>0.),other,
            eff-other,eff-score[:,0:1],eff-score.max(1,keepdims=True),
            dense(np.arange(SEEDS)==0,gap.shape),dense(np.arange(SEEDS)>K,gap.shape)]
    for lag in (2,5,12):
        legal=valid[:,lag]
        u=path[:,lag]
        heading=u/np.maximum(abs(u),1.)
        offset=delta*heading.conjugate()[:,None]
        drift=previous[:,lag]-x
        fields.extend((abs(delta-drift[:,None])*legal[:,None],
                       offset.real*legal[:,None],abs(offset.imag)*legal[:,None]))
        for term in (arc[:,lag],abs(u),abs(drift)):
            fields.append(dense(np.where(legal,term,-1.)[:,None],gap.shape))
    common=[(j-start).clip(0,60),q[:,0,0],q[:,0,1],q[:,0,:].sum(1),eff[:,0],
            score.max(1),valid.sum(1),abs(pos[:,0,0]-x)*(q[:,0,0]>0.)]
    fields.extend(dense(c[:,None],gap.shape) for c in common)
    feats=np.stack(fields,axis=2).astype('f')
    if not np.isfinite(feats).all():
        raise ValueError('Nonfinite candidate features')
    return points,ok,feats
