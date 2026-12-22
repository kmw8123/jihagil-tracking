"""Predict horizontal correction vectors with the two fixed regressors."""
from functools import lru_cache
import numpy as np
from .residual import predict,lock as earlier
from .sequence import Shift,delay
from .prepare import cache,signals,load,save,verify,checksum,score,display,evaluate,HERE,ROOT
from .texture import chunks,query
from .validate import assets,read


@lru_cache(None)
def regressors():
    return {k:load(HERE/(k+'.npz')) for k in ('offset','jitter')}


def predict_block(x,z,net):
    direction=(z[:,1]-z[:,0])/1.75
    return predict(x,net)*direction


def estimates(d,seed,s,atlas,nets):
    out={k:[] for k in nets}
    for i,(z,x) in chunks(s,atlas,np.arange(len(seed)),seed):
        for k,net in nets.items():
            v=predict_block(x,z,net)
            out[k].append(np.where(s['ok'][i]&~d['take'][i]&np.isfinite(seed[i]),v,0j))
    return {k:np.concatenate(a) for k,a in out.items()}


def variants(d,seed,c):
    a,b=c['offset'],c['jitter']
    s=Shift()
    lvl=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    u=np.stack([s.step(*v) for v in zip(lvl,a,b,d['take'],strict=True)])
    return dict(offset=seed+a,jitter=seed+b,mean=seed+.5*(a+b),smooth=seed+u[:,1],
                partial=seed+.5*u[:,1],coherent=seed+u[:,2],
                agree=seed+np.where(abs(a-b)<1.5,.5*(a+b),0j))


def one(job):
    d=signals(job)
    base=load(cache(job))
    a,_=assets(job[0])
    obs=read(job,d['t'],a.data['keys'])
    s=query(d,obs,a)
    c=estimates(d,base['raw'],s,a,regressors())
    save(cache(job,'time'),**c)
    paths={k:delay(d,display(d,v)) for k,v in variants(d,base['raw'],c).items()}
    paths['level']=delay(d,base['view'])
    return score(job,d,dict(prior=base['view'],**paths))


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/correct.py','signal_path/residual.json',
       'signal_path/residual_lock.json','signal_path/offset.npz','signal_path/jitter.npz',
       'signal_path/sequence.py','signal_path/sequence.json')}


if __name__=='__main__':
    verify(HERE/'residual_lock.json',earlier())
    verify(HERE/'correct_lock.json',lock())
    verify(HERE/'correct.json',evaluate(one))
