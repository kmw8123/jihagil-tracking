"""Run frozen correspondence networks. No reference fixes enter this step."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from route_lattice.predict import jobs,cache,mask,target,file,events,MODES,observations
from .train import (KEYS,HERE,ROOT,OUT,load,save,checksum,verify,external,infer,lock as train_lock)
from .fingerprint import series,query,features


@lru_cache(2)
def weights(yr,key):
    return load(external(yr,key)),load(HERE/f'{key}.npz')


def prediction(job,mode,key):
    if (job not in jobs() or mode not in MODES or key not in KEYS
         or OUT.resolve().is_relative_to(ROOT.resolve())):raise ValueError('Development set only')
    return OUT/job[0]/f'validation-{job[2]:03}-{mode}-{key}.npz'


def sensors(job,d,mode,keys,field,mag):
    if job not in jobs() or mode not in MODES:raise ValueError('Invalid source')
    if mode=='none':
        packet=np.zeros((len(d['t']),len(keys)),'f4')
    else:
        packets=load(file(job))
        if mode=='sparse':_,packets=mask(load(target(job)),packets,d['start'][0],mode)
        packet=events(packets,d['t'],keys)
    return series(d['active'],field,mag,packet)


def rank(survey,net,x,prior,v,take):
    level=np.where(np.isfinite(prior).all(1),prior[:,2],np.nan)
    p=prior[:,0]+1j*prior[:,1]
    candidates=query(survey,x,level)
    selected=np.flatnonzero(candidates['mask'].any(1)&~take)
    w=np.zeros(candidates['mask'].shape,'f4')
    for a in range(0,len(selected),192):
        i=selected[a:a+192]
        z,ok,feat=features(candidates,i,level,v,p)
        w[i]=infer(feat,ok,net)
    if not np.isfinite(w).all():raise ValueError('Invalid probability')
    return dict(z=candidates['z'],w=w)


def one(job):
    t=load(cache(job,'full'))['t']
    field,mag=observations(job,t)['field']
    reports={}
    for mode in MODES:
        d=load(cache(job,mode))
        keys=weights(job[0],'near')[0]['keys']
        x=sensors(job,d,mode,keys,field[:,:3],mag)
        if mode=='none' and x['r'].any():raise ValueError('Unexpected radio')
        counts=[]
        for key in KEYS:
            survey,net=weights(job[0],key)
            np.testing.assert_array_equal(keys,survey['keys'])
            p=rank(survey,net,x,d['prior'],d['active'],d['take'])
            save(prediction(job,mode,key),**p)
            counts.append(int(p['w'].any(1).sum()))
        reports[mode]=np.array([len(t),int(x['r'].any(1).sum()),*counts])
    return reports


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/train_lock.json','passage_match/training.json',
         'passage_match/near.npz','passage_match/dense.npz','passage_match/predict.py',
         'gap_control/prepare.py','slot_signal/features.py','radio_budget/run.py')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',train_lock())
    verify(HERE/'prediction_lock.json',lock())
    result={m:np.zeros(4,int) for m in MODES}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,row in enumerate(pool.map(one,jobs())):
            for k,v in row.items():result[k]+=v
            if not i%10:print('replayed',i+1,flush=True)
    out={k:dict(zip(('ticks','radio','near','dense'),map(int,v))) for k,v in result.items()}
    print(out,flush=True)
    verify(HERE/'prediction.json',out)
