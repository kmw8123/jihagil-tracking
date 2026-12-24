"""Marker-only diagnostics and training calibration, separate from position updates."""
from collections import Counter
import numpy as np
from attitude_gap.model import check,unit
from .model import clock

SLOPE=np.arange(-30.,30.1,.5)


def match(t,times):
    ix=t.searchsorted(times,side='right')-1
    check(len(ix)>1 and ix[0]==-1 and np.all(np.diff(ix)>0) and
          np.all(times[1:]-t[ix[1:]]<=.501),'Reference timing')
    return ix[1:]


def fit_motion(v,ix,y):
    """Compound alternatives. No observed time series passed to inference."""
    check(len(y)==len(ix) and (np.diff(ix)>0).all() and ix[0]>=0 and ix[-1]<len(v)
          and np.isfinite(y).all() and np.isfinite(v).all(),'Bad alignment')
    # Profiles describe incremental angle distortion, not a rotation of each endpoint.
    phase=np.exp(1j*np.deg2rad(SLOPE[:,None])*clock(v)[None,:])
    q=np.cumsum(phase*v[None,:],axis=1)[:,ix]
    c=np.sum(q.conj()*y[None,:],axis=1)
    g=unit(c)
    mag=np.sum(abs(q)**2,axis=1)
    scale=np.divide(abs(c),mag,out=np.ones(len(c)),where=mag>1.e-10)
    pred=g[:,None]*q
    full=pred*scale[:,None]
    best=lambda x:int(np.argmin(np.sum(abs(y[None,:]-x)**2,axis=1)))
    ii=int(np.flatnonzero(SLOPE==0)[0])
    i,j=best(pred),best(full)
    z=dict(static=pred[ii],static_scale=full[ii],linear=pred[i],linear_scale=full[j])
    # Training length calibration uses individual chords, not path length between
    # sparse truth samples. Robust median ignores very short displacements.
    step=np.diff(np.r_[0j,q[ii]])
    truth=np.diff(np.r_[0j,y])
    keep=(abs(step)>=3)&(abs(truth)>=3)
    ratio=np.median(abs(truth[keep])/abs(step[keep])) if keep.any() else 1.
    drift=SLOPE[i] if len(y)>=3 and mag[ii]>1.e-10 else 0.
    return z,(float(ratio),float(drift)),g[ii]


def max_rotation(p,y,r):
    """Exact hit ceiling for ONE constant angle, by endpoints of feasible arcs."""
    check(p.shape==y.shape and p.ndim==1 and np.isfinite(p).all() and
          np.isfinite(y).all() and r>0,'Invalid angular search')
    prod=abs(p)*abs(y)
    cut=(prod>0)&(abs(abs(p)-abs(y))<=r)&(abs(p)+abs(y)>r)
    mid=np.angle(p[cut].conj()*y[cut])
    half=np.arccos(np.clip((abs(p[cut])**2+abs(y[cut])**2-r*r)/(2*prod[cut]),-1.,1.))
    a=np.exp(1j*np.r_[0.,mid-half,mid+half])
    return int(np.max((abs(a[:,None]*p-y)<=r+1.e-8).sum(1)))


def scale_along(p,y):
    """Projection on each ray. Scaling is nonnegative, no translation allowed."""
    k=np.maximum(0.,np.real(p.conj()*y))
    return np.divide(k,abs(p)**2,out=np.zeros(len(k)),where=abs(p)>1.e-8)


def decompose(v,off,ix,y,paths):
    n=len(y)
    raw=paths['relative'][ix]
    rb=paths['rebase'][ix]
    rotation,_,alpha=fit_motion(v,ix,y)
    # Fit a single nonnegative multiplier to the complete rebased trajectory.
    ratio=max(0.,float(np.vdot(rb,y).real))/max(1.e-10,float(np.vdot(rb,rb).real))
    retro=dict(final_rotation=raw*off[-1],fixed_scale=rb*ratio,**rotation)
    bound=Counter()
    for r in (3,5):
        bound[f'single_rotation_{r}']=max_rotation(raw,y,r)
        bound[f'free_rotation_{r}']=int((abs(abs(raw)-abs(y))<=r+1.e-8).sum())
        bound[f'free_scale_{r}']=int((abs(rb*scale_along(rb,y)-y)<=r+1.e-8).sum())
    check(bound['single_rotation_5']<=bound['free_rotation_5'],'Invalid upper bound')
    stable=ix>=119
    delta=abs(rb-paths['forward'][ix])
    gap=np.diff(np.r_[0j,raw])
    gt=np.diff(np.r_[0j,y])
    usable=(abs(gt)>=3.)&(abs(gap)>=3.)
    alignment=gap*off[-1]*gt.conj()
    angles=abs(np.angle(alignment,deg=True))
    residual=abs(abs(raw)-abs(y))
    observed=dict(radial_sq=residual**2,angular_sq=np.maximum(0.,abs(rb-y)**2-residual**2),
                  vector_bias=abs(gap)-abs(gt),chord_abs_error=abs(abs(gap)-abs(gt)),
                  early_angle=angles[usable&(ix<(len(v)/2))],
                  late_angle=angles[usable&(ix>=(len(v)/2))],
                  tail_offset=delta[stable],fit_yaw_gap=np.array([abs(np.angle(alpha*off[-1].conj(),deg=True))]))
    return retro,bound,observed


def err(z,y):
    return np.c_[abs(z-y),abs(np.diff(np.r_[0j,z-y]))]


def evaluate(v,off,ix,y,paths):
    retro,bound,observed=decompose(v,off,ix,y,paths)
    current={k:err(x[ix],y) for k,x in paths.items()}
    jumps={k:abs(np.diff(np.r_[0j,x])) for k,x in paths.items()}
    check((jumps['limited']<=1.500001).all(),'Cap exceeded')
    return current,jumps,{k:err(x,y) for k,x in retro.items()},bound,observed


def mean(x):
    return round(float(x.mean()),5) if len(x) else None


def median(x):
    return round(float(np.median(x)),5) if len(x) else None


def metrics(data,base,step=None):
    loc,vec=data.T
    correct=loc<=5
    num=lambda x:int(np.count_nonzero(x))
    result=dict(pass3=num(loc<=3),pass5=num(correct),gain=num(~base&correct),loss=num(base&~correct),
                cumulative_mean=mean(loc),cumulative_median=median(loc),
                cumulative_rmse=round(float(np.sqrt(np.mean(loc**2))),5),
                segment3=num(vec<=3),segment5=num(vec<=5),segment_mean=mean(vec),segment_median=median(vec))
    if step is not None:
        result.update(over_cap=num(step>1.500001),over_5m=num(step>5.),max_step=round(float(step.max()),5))
    check(result['pass5']==num(base)+result['gain']-result['loss'],'Invalid paired totals')
    return result


def summary(records):
    check(len(records)>0,'Empty group')
    def cat(i,k):
        return np.concatenate([row[i][k] for row in records])
    base=cat(0,'forward')[:,0]<=5.
    measured={k:metrics(cat(0,k),base,cat(1,k)) for k in records[0][0]}
    diagnostic={k:metrics(cat(2,k),base) for k in records[0][2]}
    bound=Counter()
    for row in records:
        bound.update(row[3])
    observations={k:dict(n=len(cat(4,k)),mean=mean(cat(4,k)),median=median(cat(4,k)))
                  for k in records[0][4]}
    for key in ('linear','linear_scale'):
        check(diagnostic[key]['cumulative_rmse']<=diagnostic[key.replace('linear','static')]['cumulative_rmse']+
              .00002,'Nested family')
    check(bound['single_rotation_5']>=diagnostic['static']['pass5'],'Invalid angular optimum')
    return dict(walks=len(records),marks=len(base),ticks=len(cat(1,'forward')),online=measured,
                retrospective=diagnostic,ceiling=bound,diagnostics=observations)
