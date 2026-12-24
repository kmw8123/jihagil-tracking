"""No post-start labels in replay. Complete all tracks before scoring."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import model,cache,estimate,stamp,save,read,check,LOCAL

ARMS=('previous','protected','fused',*model.MODES)


def version():
    return stamp('MODEL.md model.py replay.py distance.json inputs.json ../route_evidence/motion.py '
                 '../route_transfer/online.py ../yaw_anchor/motion.py')


def main():
    src=version()
    check(read('inputs')['source']==cache.version() and
          read('distance')['source']==estimate.version(),'Changed inputs')
    beta=np.array(read('distance')['beta'])
    idx=cache.site.ready()
    files={}
    current=None
    for s,i,d in cache.rows():
        if current!=s:
            maps=model.atlas(cache.site.training(s,idx))
            current=s
        b=d['base']
        v=d['v']
        full=model.replay(dict(base=b,v=v,gyro=d['gyro']),beta,maps)
        n=len(b)//2
        half=model.replay(dict(base=b[:n],v=v[:n],gyro=d['gyro']),beta,maps)
        for k,r in full.items():
            cache.study.validate_display(b,r)
            np.testing.assert_allclose(r[:n],half[k],atol=1e-8,rtol=0.,equal_nan=True)
        f=LOCAL/f'views-{s}-{i}.npz'
        files[f.name]=cache.bank.store(f,dict(previous=b,protected=d['protected'],fused=d['fused'],
                                            t=d['t'],origin=d['origin'],**full))
        print(s,i,len(v),[int((np.linalg.norm(r[:,:2]-b[:,:2],axis=1)>.1).sum())
                          for r in full.values()],flush=True)
    check(src==version() and len(files)==9,'Changed sites')
    save('views',dict(source=src,walks=len(files),cuts=len(files),index=cache.lock('views',files)))


def frozen():
    check(read('views')['source']==version(),'Changed views')
    for s,i,d in cache.rows('views'):
        yield s,i,dict(t=d['t'],origin=d['origin'],base=d['previous']),{k:d[k] for k in ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
