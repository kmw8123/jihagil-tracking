"""Causal short displacement extrapolation. No ahead-of-time measurement input."""
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer.online import cap
from yaw_anchor.motion import reverse
from . import joint,cache,estimate,read,save,stamp,digest,check,LOCAL

ARMS=('previous','screen','imu','short','blend','long')
HORIZON={'screen':3,'imu':3,'short':1,'blend':3,'long':6}


def version():
    return stamp('DELAY.md delay.py attribution.json combined.json joint.py inputs.json '
                 'estimate.py ../route_transfer/online.py ../yaw_anchor/motion.py')


def velocities(b,v):
    check(len(v)==len(b) and v.ndim==1 and np.isfinite(v).all() and
          b.shape==(len(v),3) and np.array_equal(np.isfinite(b).all(1),np.isfinite(b).any(1)),
          'Paired estimates required')
    start=estimate.boundaries(b[:,2])
    i=np.arange(len(b))
    z=b[:,0]+1j*b[:,1]
    valid=np.isfinite(z)
    a=v.cumsum()
    j=np.maximum(start,i-4)
    dz=np.where(valid,z-z[j],0j)
    u=a-a[j]
    # Estimate signed yaw from moves which ended at least one second ago.
    term=dz*u.conj()
    mag=abs(term)
    weight=np.minimum(1.,mag/1.8)
    last=np.maximum(start,i-1)
    first=np.maximum(start,i-35)
    def recent(value):
        s=np.r_[value.dtype.type(0),value.cumsum()]
        return s[last]-s[first]
    yaw=recent(weight*term/mag.clip(.01))
    count=recent(weight)
    trust=(abs(yaw)/(count+3.)).clip(0.,1.)
    unit=np.exp(1j*np.angle(yaw))
    k=np.maximum(start,i-3)
    span=(i-k).clip(1)
    raw=(a-a[k])/span
    screen=np.where(valid,z-z[k],0j)/span
    projected=raw*((1.-trust)+trust*unit)
    agree=((projected*screen.conj()).real/(abs(projected)*abs(screen)).clip(.025)).clip(0.,1.)
    arc=np.cumsum(abs(v))
    straight=(abs(a-a[k])/(arc-arc[k]).clip(.08)).clip(0.,1.)
    mean=(.62*projected+.38*screen)*(.35+.65*agree)*straight
    return start,screen,raw,mean


def advance(b,start,motion,horizon):
    result=b.copy()
    last=None
    vel=offset=0j
    for i,x in enumerate(b):
        if not np.isfinite(x).all():
            continue
        here=complex(*x[:2])
        if last is None:
            pos=here
        else:
            if start[i]==i:
                offset=vel=0j
            else:
                target=cap(horizon*motion[i],3.)
                offset+=cap(.65*(target-offset),.70)
            step=cap(here+offset-pos,1.5*(i-last))
            base=here-complex(*b[last,:2])
            if reverse(vel,step) and not reverse(vel,base):
                step=cap(base,1.5*(i-last))
            pos+=step
            vel=step
        last=i
        result[i,:2]=pos.real,pos.imag
    return result


def run(b,v):
    start,s,u,a=velocities(b,v)
    return dict(previous=b,**{k:advance(b,start,{'screen':s,'imu':u}.get(k,a),h)
                              for k,h in HORIZON.items()})


def main():
    src=version()
    files={}
    for (s,i,d),(site,j,q) in zip(cache.rows(),joint.sealed('combined'),strict=True):
        check((s,i)==(site,j),'Different walks')
        np.testing.assert_array_equal(q['t'],d['t'])
        b=q['residual']
        paths=run(b,d['v'])
        n=len(b)//2
        for k,part in run(b[:n],d['v'][:n]).items():
            cache.study.validate_display(b,paths[k])
            np.testing.assert_allclose(part,paths[k][:n],rtol=0.,atol=1e-7,equal_nan=True)
        f=LOCAL/f'delay-{s}-{i}.npz'
        files[f.name]=cache.bank.store(f,dict(t=d['t'],origin=d['origin'],**paths))
    check(src==version() and len(files)==9,'Incomplete screen capture')
    save('delay',dict(source=src,walks=9,cuts=9,index=cache.lock('delay',files)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
