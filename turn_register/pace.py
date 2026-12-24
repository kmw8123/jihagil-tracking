"""Gate movement compensation by coherent progress in the measured and displayed paths."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_evidence.motion import follow
from . import delay,cache,joint,check,stamp,read,save,LOCAL,digest


ARMS=('previous','inertial','paired','paced','mild')


def version():
    return stamp('PACE.md pace.py delay.py delay-scores.json combined.json '
                 '../route_evidence/motion.py ../yaw_anchor/motion.py')


def offsets(b,v):
    first,_,_,velocity=delay.velocities(b,v)
    t=np.arange(len(v))
    age=t-first
    j=np.maximum(first,t-6)
    p=b[:,0]+1j*b[:,1]
    d=np.where(np.isfinite(p),p-p[j],0j)
    a=np.cumsum(v)
    s=a-a[j]
    length=np.cumsum(abs(v))
    walked=np.r_[0.,np.where(np.isfinite(np.diff(p)),abs(np.diff(p)),0.)].cumsum()
    clip=lambda x:np.clip(x,0.,1.)
    mobile=clip((abs(s)-1.)/1.2)*clip((abs(s)/(length-length[j]).clip(.01)-.6)/.3)
    visible=clip((abs(d)-.8)/1.4)*clip((abs(d)/(walked-walked[j]).clip(.01)-.4)/.4)
    support=clip(((velocity*d.conj()).real/(abs(d)*abs(velocity)).clip(.01)-.25)/.55)
    base=3.*velocity*mobile
    paired=base*visible*support
    active=paired*clip((age-12)/4.)
    return {'inertial':(a-a[j])*.5*mobile,'paired':paired,'paced':active,'mild':.5*active}


def run(b,v):
    out=dict(previous=b)
    for key,offset in offsets(b,v).items():
        q=b.copy()
        change=offset*np.minimum(1.,2.4/abs(offset).clip(.01))
        q[:,0]+=change.real
        q[:,1]+=change.imag
        out[key]=follow(b,q,'heading')
    return out


def main():
    src=version()
    files={}
    for (s,i,d),(a,j,q) in zip(cache.rows(),joint.sealed('combined'),strict=True):
        check((s,i)==(a,j),'Motion order')
        np.testing.assert_array_equal(q['t'],d['t'])
        b=q['residual']
        n=len(b)//2
        out=run(b,d['v'])
        for k,part in run(b[:n],d['v'][:n]).items():
            cache.study.validate_display(b,out[k])
            np.testing.assert_allclose(part,out[k][:n],atol=1e-7,rtol=0.,equal_nan=True)
        f=LOCAL/f'pace-{s}-{i}.npz'
        files[f.name]=cache.bank.store(f,dict(t=d['t'],origin=d['origin'],**out))
    check(version()==src and len(files)==9,'Unexpected coverage')
    save('pace',dict(source=src,index=cache.lock('pace',files),walks=9,cuts=9))


def frozen():
    path=LOCAL/'pace.json'
    doc=read('pace')
    check(doc['source']==version() and doc['index']==digest(path),'Changed output')
    files=json.loads(path.read_text('utf8'))
    for s,i,d in cache.rows():
        file=LOCAL/f'pace-{s}-{i}.npz'
        check(digest(file)==files[file.name],'Prediction changed')
        with np.load(file,allow_pickle=False) as a:
            np.testing.assert_array_equal(d['t'],a['t'])
            yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous'],gyro=bool(d['gyro'])),{
                          k:a[k] for k in ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
