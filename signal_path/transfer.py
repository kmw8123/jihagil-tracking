"""Leave one venue out of training both new MLPs; keep its permitted training atlas."""
import json
from functools import lru_cache
import numpy as np
from .prepare import (HERE,ROOT,OUT,YEARS,load,save,cache,signals,display,score,checksum,verify,
                       ProcessPoolExecutor,evaluate)
from .validate import assets,corrections,read
from .train import example_cache,train
from .sequence import select,delay


def location(yr,name):
    if yr not in YEARS or name not in ('direct','augmented') or OUT.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Invalid held venue')
    return OUT/yr/f'other-{name}.npz'


def fit(excluded):
    selected=[k for k in YEARS if k!=excluded]
    rows=[load(example_cache(y)) for y in selected]
    x,e,a=[np.concatenate([r[k] for r in rows]) for k in ('x','err','aug')]
    info=dict(included=selected,marks=int((a==0).sum()))
    for name,use in [('direct',a==0),('augmented',a>=0)]:
        net,curve=train(x[use],np.ones(e[use].shape,bool),e[use],epochs=26)
        save(location(excluded,name),**net)
        info[name]=dict(samples=int(use.sum()),last_loss=curve[-1])
    print('held out',excluded,info['marks'],flush=True)
    return info


@lru_cache(None)
def models(yr):
    return {k:load(location(yr,k)) for k in ('direct','augmented')}


def one(job):
    yr=job[0]
    atlas=assets(yr)[0]
    d=signals(job)
    base=load(cache(job))
    obs=read(job,d['t'],atlas.data['keys'])
    c=corrections(d,base['raw'],obs,atlas,models(yr))
    raw=select(d,base['raw'],c)['slight']
    return score(job,d,dict(prior=base['view'],level=delay(d,base['view']),
                       held=delay(d,display(d,raw))))


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/transfer.py','signal_path/TRANSFER.md',
           'signal_path/sequence.json','signal_path/sequence_lock.json','signal_path/train_lock.json')}


if __name__=='__main__':
    verify(HERE/'transfer_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        fitted=dict(zip(YEARS,pool.map(fit,YEARS),strict=True))
    verify(HERE/'transfer_fit.json',fitted)
    result=evaluate(one)
    baseline=json.loads((HERE/'sequence.json').read_text('utf8'))['scores']
    for y,s in result['scores'].items():assert s['level']==baseline[y]['level']
    verify(HERE/'transfer.json',result)
