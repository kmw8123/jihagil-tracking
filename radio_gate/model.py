"""Gate a bounded magnetic screen using information already observed."""
import numpy as np
from magnetic_path import steady
from route_transfer.online import cap
from . import receiver,check

coord=steady.m.old.coord
WIDTH=16+4*12
CUTS=(0.,.02,.05,.1,.2,2.)
HOLD=2.


def state(t,v,base,target,score):
    n=len(t)
    check(n>0 and np.isfinite(v).all() and base.shape==(n,3)
          and target.shape==score.shape==v.shape==(n,) and np.all(np.isfinite(target)|~np.isfinite(score))
          and np.all(np.isfinite(score)|np.isneginf(score)),'Invalid estimate')
    check(np.all(np.isfinite(base).all(1)|np.isnan(base).all(1)),'Partial fix')
    return steady.apply(t,base,(target,score,None),v,.02)


def design(t,v,base,target,score,pulse):
    screen,begin=state(t,v,base,target,score)
    r=receiver.signals(t,pulse)
    live=np.isfinite(base).all(1)
    z,b=np.where(live,coord(base),0j),np.where(live,coord(screen),0j)
    n=len(t)
    i=np.arange(n)
    u=np.cumsum(v)
    d=b-z
    valid=np.isfinite(score)&live
    q=np.where(valid,score,0.)
    proposal=np.where(valid,target,z)
    support=np.r_[False,abs(proposal[1:]-proposal[:-1]-v[1:])<=3.]
    stable=(q>.02)&np.r_[False,q[:-1]>.02]&support&(i>begin)
    # Counters describe past experiences of this same tracked floor.
    order=np.maximum.accumulate(np.where(stable,i,-100))
    age=np.where(order>=begin,i-order,100).clip(0,100)
    features=[r['age'],r['recent'],r['count'],r['trust'],np.minimum(i-begin,60),
              valid,q,stable,age,abs(proposal-z),abs(proposal-b),abs(d),abs(v),
              np.maximum(0,q)*abs(proposal-z),pulse[:,0],pulse[:,1]]
    def total(x):
        return np.r_[0.,np.cumsum(x,dtype=float)]
    a,best,c,total_v,total_z,total_b=map(total,(stable,np.maximum(q,0.),valid,
             abs(v),abs(np.diff(z,prepend=z[0])),abs(np.diff(b,prepend=b[0]))))
    for lag in (2,6,12,24):
        j=np.maximum(i-lag,begin)
        k=np.maximum(i-lag+1,begin)
        step=u-u[j]
        free=z-z[j]
        adjusted=b-b[j]
        delta=free-step
        other=adjusted-step
        forward=(d*step.conjugate()).real/np.maximum(abs(step),.05)
        features.extend([a[i+1]-a[k],best[i+1]-best[k],c[i+1]-c[k],total_v[i+1]-total_v[j+1],
                         total_z[i+1]-total_z[j+1],total_b[i+1]-total_b[j+1],
                         abs(step),abs(delta),abs(other),abs(d-d[j]),forward,abs(d[j])])
    x=np.column_stack(features).astype('f4')
    check(x.shape==(n,WIDTH) and np.isfinite(x).all(),'Invalid features')
    return dict(base=base,begin=begin,screen=screen,x=x,scale=r['scale'],age=r['age'])


def accept(data,gain,threshold,rule=True):
    if threshold==HOLD:
        return np.zeros(len(data['base']))
    weight=(gain>threshold).astype(float)
    if rule:
        weight*=data['scale']
    return weight


def blend(data,weight):
    # Limit the change of the added offset. Do not average over a floor boundary.
    base=data['base']
    n=len(base)
    check(weight.shape==(n,) and ((weight>=0.)&(weight<=1.)).all(),'Bad weight')
    z=coord(base)
    goal=(coord(data['screen'])-z)*weight
    out=base.copy()
    delta=0j
    prev=0j
    last=None
    for i in range(n):
        if not np.isfinite(z[i]):
            delta=0j
            continue
        if i==data['begin'][i]:
            delta=0j
        else:
            delta+=cap(goal[i]-delta,min(.35,.40*abs(z[i]-z[i-1])))
        aim=z[i]+delta
        step=aim-prev
        bound=1.5*(i-last) if last is not None else np.inf
        prev=aim if abs(step)<=bound+1.e-11 else prev+cap(step,bound)
        last=i
        out[i,:2]=prev.real,prev.imag
    return out


def utility(d):
    return .65*(d<=5.)+.20*(d<=3.)+.15*np.exp(-.5*(d/4.)**2)


def examples(d,w):
    y=w['marks']
    j=w['t'].searchsorted(y[:,0],side='right')-1
    check((j>=0).all() and (y[:,0]-w['t'][j]<=.501).all(),'Stale label')
    ok=d['base'][j,2]==y[:,3]
    use=ok&(abs(coord(d['screen'])[j]-coord(d['base'])[j])>.03)
    def outcome(screen):
        return utility(abs(coord(screen)[j]-w['truth']))
    u=outcome(d['screen'])-outcome(d['base'])
    return d['x'][j[use]],u[use],dict(marks=len(j),eligible=int(ok.sum()),examples=int(use.sum()),
             helped=int((use&(u>.4)).sum()),hurt=int((use&(u<-.4)).sum()))
