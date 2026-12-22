"""Fixed evaluation of registered indoor walks. No target injection in prediction."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from walking_signal.view import (display,smooth,score,package,paired,dest,mode,asset,predfile)
from signal_match.align import likelihood
from causal_audit.isolated import isolated
from .fit import HERE,ROOT,OUT,KEYS,YEARS,VAL,load,save,path,observations,causal,checksum,verify,signature


@lru_cache(None)
def models(yr):
    result={}
    metadata=json.loads((HERE/'training.json').read_text('utf8'))[yr]['models']
    for key in KEYS:
        f=path(yr,key)
        if checksum(f)!=metadata[key]['hash']:raise ValueError('Survey weights differ')
        data=load(f)
        cells=data.pop('points')
        result[key]=data,cells
    np.testing.assert_array_equal(result['root'][1],asset(yr,'combined')[1])
    return result


def one(job):
    yr,part,j=job
    if part!='validation':raise ValueError(job)
    d=load(dest(job))
    prior=np.c_[d['plain'][:,:2],d['prior'][:,2]]
    d=dict(mode(d,'field'),prior=prior)
    x,ok=observations(job,d['t'])['combined']
    inputs=causal(x,d['v'],'combined'),ok
    obs=load(predfile(job))['combined']
    sets={'prior':(asset(yr,'combined')[1],obs)}
    for k,a in models(yr).items():sets[k]=likelihood(a,inputs)
    raw={k:isolated(d,pts,p) for k,(pts,p) in sets.items()}
    paths={k:smooth(d,display(d,z,True)) for k,z in raw.items()}
    save(OUT/yr/f'validation-{j:03}.npz',**raw)
    return score(job,d,paths)


def lock():
    return {n:checksum(ROOT/n) for n in ('survey_align/validate.py','survey_align/training.json',
          'survey_align/train_lock.json','causal_audit/isolated.py','walking_signal/factor.json')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs)):
            rows.append(r)
            if i%15==0:print(i+1,flush=True)
    stat=package(rows)
    stat['routes']=paired(rows)
    original=json.loads((ROOT/'walking_signal/factor.json').read_text('utf8'))['scores']
    for yr,data in stat['scores'].items():
        assert data['prior']['pass5']==original[yr]['floor_input']['pass5']
    for k,s in stat['scores']['all'].items():
        print(k,s['pass5'],s['pass3'],s['p90_m'],stat['motion'][k]['reverse_pct'])
    verify(HERE/'validation.json',stat)
