"""Position proposals are generated without any marker, destination or time annotations."""
import numpy as np
from .validate import load,local,save,choose,replay,score,checksum,verify,HERE,ROOT,evaluate
from .train import lock as train_lock
from .hypotheses import collect,output
from .network import infer


def proposal(d,net,selected=None):
    q=dict(prior=d['prior'],v=d['delta'])
    if selected is None:selected=np.arange(len(d['v']))
    results=[]
    for i,(z,m,x) in collect(q,d['pts'],d['p'],selected):
        weight=infer(x,m,net)
        pure,guided,conf=output(z,weight,d['z'][i])
        support=m.reshape(len(m),-1,4).any(2)
        # Do not replace the prior with a lone stale sample.
        ok=(support.sum(1)>=2)&support[:,:4].any(1)&~d['take'][i]
        results.append((np.where(ok,pure,d['z'][i]),np.where(ok,guided,d['z'][i]),np.where(ok,conf,0.)))
    return tuple(np.concatenate(v) for v in zip(*results))


def fuse(z,other,natural,guided,conf):
    local=np.where(abs(other-z)<=6.,.5*(other-z),0.)
    correction=np.where(abs(guided-z)<=6.,.5*(guided-z),0.)
    safe=z+local
    reachable=abs(guided-safe)<=6.
    both=(abs(natural-z)>6.)&(abs(natural-other)<4.)&(conf>.55)
    return dict(pure=natural,guided=guided,local=z+correction,
            nearby=safe+.5*np.where(reachable,guided-safe,0.),
            avg=z+.5*(correction+local),
            supported=np.where(both,natural,safe),mapped=safe)


def one(job):
    d=load(local(job))
    bank=load(local(job,'filtered'))
    net=load(HERE/'model.npz')
    a,b,c=proposal(d,net)
    raw=fuse(d['z'],bank['z'],a,b,c)
    paths=replay(d,raw)
    np.testing.assert_allclose(paths['mapped'],bank['local'],atol=1.e-6,rtol=0.)
    save(local(job,'position'),a=a,b=b,c=c,**paths)
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/train_lock.json','corridor_bank/training.json',
              'corridor_bank/model.npz','corridor_bank/predict.py','corridor_bank/validation.json')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',train_lock())
    verify(HERE/'predict_lock.json',lock())
    verify(HERE/'prediction.json',evaluate(one))
