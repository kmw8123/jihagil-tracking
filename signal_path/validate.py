"""Replay the local path scorer without label times before opening reference points."""
from functools import lru_cache
import numpy as np
from corridor_bank.network import infer
from .prepare import (HERE,ROOT,cache,load,save,signals,display,score,evaluate,checksum,verify)
from .survey import read,atlas_file
from .texture import Atlas,query,chunks
from .train import lock as train_lock


@lru_cache(None)
def assets(yr):
    return Atlas(load(atlas_file(yr,-1))),{k:load(HERE/(k+'.npz')) for k in ('direct','augmented')}


def corrections(d,raw,obs,atlas,models,idx=None):
    s=query(d,obs,atlas)
    if idx is None:idx=np.arange(len(d['prior']))
    shifts={k:[] for k in models}
    confidences={k:[] for k in models}
    for i,(z,x) in chunks(s,atlas,idx,raw[idx]):
        for name,net in models.items():
            weight=infer(x,np.ones(z.shape,bool),net)
            delta=z-z[:,:1]
            mean=(weight*delta).sum(1)
            valid=~d['take'][i]&s['ok'][i]&np.isfinite(raw[i])
            shifts[name].append(np.where(valid,mean,0j))
            confidences[name].append(np.where(valid,np.sqrt((weight*abs(delta-mean[:,None])**2).sum(1)),0.))
    return {k:np.concatenate(v) for k,v in list(shifts.items())+
                  [('conf_'+k,v) for k,v in confidences.items()]}


def choices(raw,motion,c):
    a,b=c['augmented'],c['direct']
    align=motion/np.maximum(1.e-8,abs(motion))
    along=(a*np.conj(align)).real*align
    same=np.where(abs(a-b)<2.,.5*(a+b),0j)
    return dict(direct=raw+b,augmented=raw+a,partial=raw+.5*a,agree=raw+same,
                confident=raw+np.where(c['conf_augmented']<3.,a,0j),along=raw+along,across=raw+a-along)


def one(job):
    d=signals(job)
    base=load(cache(job))
    atlas,nets=assets(job[0])
    obs=read(job,d['t'],atlas.data['keys'])
    c=corrections(d,base['raw'],obs,atlas,nets)
    save(cache(job,'scores'),**c)
    z=np.cumsum(np.r_[0j,d['delta']])
    ix=np.arange(1,len(z))
    diff=z[ix]-z[(ix-4).clip(0)]
    points=choices(base['raw'],diff,c)
    paths={k:display(d,t) for k,t in points.items()}
    save(cache(job,'mix'),**paths)
    return score(job,d,dict(prior=base['view'],**paths))


def lock():
    return {n:checksum(ROOT/n) for n in ('signal_path/validate.py','signal_path/train_lock.json',
       'signal_path/base.json','signal_path/training.json','signal_path/augmented.npz',
       'signal_path/direct.npz','signal_path/examples.json')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',train_lock())
    verify(HERE/'validation_lock.json',lock())
    verify(HERE/'validation.json',evaluate(one,2))
