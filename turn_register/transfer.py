"""Locally register the observed trajectory to its own recent motion and check map support."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import replay,estimate,cache,model,check,stamp,digest,read,save,LOCAL
from route_evidence.motion import follow

ARMS=('previous','shape','consistent','regress','support','hybrid')


def version():
    return stamp('TRANSFER.md transfer.py scores.json views.json model.py estimate.py cache.py '
                 '../route_evidence/motion.py')


def registration(v,b,gyro,fit=True):
    n=len(v)
    t=np.arange(n)
    cut=estimate.boundaries(b[:,2])
    u=v.cumsum()
    arc=abs(v).cumsum()
    z=b[:,0]+1j*b[:,1]
    ix=t[:,None]-np.arange(49)
    valid=(ix>=cut[:,None])&np.isfinite(z)[:,None]
    ix=np.where(valid,ix,t[:,None])
    step=arc[:,None]-arc[ix]
    x=u[ix]-u[:,None]
    y=np.where(valid,z[ix]-z[:,None],0j)
    w=np.exp(-(t[:,None]-ix)/26.-step/20.)*valid*(step<=22.)
    weight=w
    for _ in range(3):
        s=weight.sum(1).clip(.01)
        mean=lambda mat:(mat*weight).sum(1)/s
        centre=mean(x)
        obs=mean(y)
        a=np.ones(n,complex)
        if fit:
            xc=x-centre[:,None]
            energy=mean(abs(xc)**2)
            prior=6. if gyro else 3.
            a=(mean(xc.conj()*(y-obs[:,None]))+prior)/(energy+prior)
            a=np.exp(1j*np.angle(a))*np.clip(abs(a),.74,1.26)
        shift=obs-a*centre
        residual=abs(y-x*a[:,None]-shift[:,None])
        weight=w/(1.+(residual/3.)**2)
    return np.where((s>=5.)&(np.max(step,axis=1)>=3.),shift*np.minimum(1.,4./abs(shift).clip(.01)),0j)


def reliability(v,b,maps):
    f=b[:,2]
    arc=abs(v).cumsum()
    z=b[:,0]+1j*b[:,1]
    distances=np.full(len(b),np.inf)
    for level,m in maps.items():
        use=(f==level)&np.isfinite(z)
        distances[use]=m.tree.query(model.vector(z[use]),k=1)[0]
    t=np.arange(len(v))
    first=np.maximum(estimate.boundaries(f),t-72)
    j=np.searchsorted(arc,arc[:,None]-np.arange(0,19,1.5))
    ok=j>=first[:,None]
    j=j.clip(0,len(v)-1)
    ratio=(ok&(distances[j]<=3.5)).sum(1)/ok.sum(1).clip(1)
    return np.where((arc-arc[first]>=9.)&np.isfinite(z),np.clip((ratio-.55)/.35,0.,1.),0.)


def process(d,q,maps):
    check(set(d)=={'base','v','gyro'},'Motion only')
    b,v,gyro=d['base'],d['v'],d['gyro']
    a=registration(v,b,gyro)
    raw=registration(v,b,gyro,False)
    weight=reliability(v,b,maps)
    reg=q[:,0]-b[:,0]+1j*(q[:,1]-b[:,1])
    path=np.where(np.isfinite(reg),reg,0j)
    out=dict(previous=b,shape=q)
    for k,shift in [('consistent',raw),('regress',a),('support',weight*path),
                    ('hybrid',weight*path+(1.-weight)*.85*a)]:
        target=b.copy()
        target[:,0]+=shift.real
        target[:,1]+=shift.imag
        out[k]=follow(b,target,'heading')
    return out


def main():
    src=version()
    idx=cache.site.ready()
    files={}
    current=None
    for (s,i,d),(site,j,view) in zip(cache.rows(),cache.rows('views'),strict=True):
        check((s,i)==(site,j),'Replay order')
        np.testing.assert_array_equal(d['base'],view['previous'])
        if s!=current:
            current=s
            maps=model.atlas(cache.site.training(s,idx))
        n=len(d['t'])//2
        def run(m):
            return process(dict(base=d['base'][:m],v=d['v'][:m],gyro=d['gyro']),
                           view['shape'][:m],maps)
        output=run(None)
        for key,r in run(n).items():
            cache.study.validate_display(d['base'],output[key])
            np.testing.assert_allclose(r,output[key][:n],atol=1e-7,rtol=0.,equal_nan=True)
        f=LOCAL/f'transfer-{s}-{i}.npz'
        files[f.name]=cache.bank.store(f,dict(t=d['t'],origin=d['origin'],**output))
    check(src==version() and len(files)==9,'Input drift')
    save('transfer',dict(source=src,walks=len(files),cuts=len(files),index=cache.lock('transfer',files)))
    print('All alternative outputs frozen')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
