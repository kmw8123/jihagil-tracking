"""Direction-loss diagnosis and causal recovery. Never select by venue or record number."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .validate import (assets,step,jobs,file,load,events,context,causal,observations,mix,
        likelihood,combine,isolated,tracks,score,HERE,ROOT,checksum,verify,package,paired)
from .orbit_fit import features,model_path,lock as train_lock
from .orbit import alternatives,missing
from .extract import save


@lru_cache(None)
def orbit_model(yr):
    metadata=json.loads((HERE/'orbit_train.json').read_text('utf8'))[yr]
    if not metadata['supported']:return None
    if metadata['sha256']!=checksum(model_path(yr)):raise ValueError('Orbit model mismatch')
    return load(model_path(yr)),assets(yr)[0]['prior'][1]


def inputs(job,d):
    yr=job[0]
    weights,keys=assets(yr)
    observed=observations(job,d['t'])
    x,ok=observed['combined']
    xx=causal(x,d['v'],'combined')
    pts,p=likelihood(weights['prior'],(xx,ok))
    r,ready=context(events(load(file(job)),d['t'],keys))
    if orbit_model(yr) is None:return pts,p,np.zeros_like(p),np.zeros(len(p),bool)
    b=likelihood(weights['full'],(mix(xx,r,'full'),ready))[1]
    a=likelihood(orbit_model(yr),(features(xx,r),ready))[1]
    return pts,combine(p,b,ready,.5),a,missing(observed['field'][1])


def one(job):
    d,q=step(job)
    pts,p,a,absent=inputs(job,d)
    base=isolated(q,pts,p)
    paths=tracks(q,{'prior':base})
    changes={}
    for rot,tag in ((1.,''),(1j,'rotate_')):
        variants=alternatives(q['prior'],rot*q['v'],pts,a)
        for key,(z,ok,v) in variants.items():
            # Counterfactual experiment on all records. Fall back where the radio has no support.
            k=tag+key+'_always'
            data=dict(q,v=np.where(ok,v,q['v']))
            paths.update(tracks(data,{k:np.where(ok,z,base)}))
            if rot==1.:
                take=ok&absent
                data=dict(q,v=np.where(take,v,q['v']))
                paths.update(tracks(data,{key:np.where(take,z,base)}))
                changes[key]=int(take.sum())
            elif key!='keep':
                np.testing.assert_allclose(paths[k],paths[key+'_always'],atol=1.e-6,rtol=0.)
    old=load(file(job,'prediction'))
    np.testing.assert_allclose(paths['prior'],old['half_full'],atol=1.e-6,rtol=0.)
    save(file(job,'shift'),**paths)
    return score(job,d,paths),changes


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/orbit_train.json','slot_signal/orbit_train_lock.json',
            'slot_signal/orbit.py','slot_signal/orbit_eval.py','slot_signal/validation_lock.json')}


if __name__=='__main__':
    verify(HERE/'orbit_train_lock.json',train_lock())
    verify(HERE/'orbit_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs())):
            rows.append(r)
            if i%15==0:print(i+1,flush=True)
    data=[r[0] for r in rows]
    report=package(data)
    report['routes']=paired(data)
    report['changes']={k:dict(ticks=sum(r[1][k] for r in rows),records=sum(r[1][k]>0 for r in rows)) for k in rows[0][1]}
    previous=json.loads((HERE/'validation.json').read_text('utf8'))
    for yr,r in report['scores'].items():
        for k in ('pass5','pass3','floor_count','changes_joint','p90_m','wrong_xy_only'):
            assert r['prior'][k]==previous['scores'][yr]['half_full'][k]
    for k,d in report['scores']['all'].items():
        print(k,d['pass5'],d['pass3'],d['gain'],d['loss'],d['p90_m'],report['motion'][k]['reverse_pct'])
    print(report['changes'])
    verify(HERE/'orbit.json',report)
