"""Paired comparisons using the same motion, level estimates and display controller."""
import json
from functools import lru_cache
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from route_vote.validate import tracks,score,paired,package,geo,atlas
from .prepare import jobs,local,load,HERE,ROOT,checksum,verify,signature,save
from .model import run,choose


@lru_cache(None)
def map_index(yr):
    return atlas(geo(yr)[0])


def replay(d,raw):
    out=tracks(dict(d,v=d['active']),dict(prior=d['z'],**raw))
    np.testing.assert_allclose(out['prior'],d['out'],atol=1.e-6,rtol=0.)
    return out


def one(job):
    d=load(local(job))
    index=map_index(job[0])
    z,c,a=run(d,index)
    raw=choose(d['z'],z,c,a)
    solo=run(d,index,size=1)[0]
    raw['single']=solo
    raw['unmapped']=run(d,None)[0]
    out=replay(d,raw)
    save(local(job,'filtered'),z=z,c=c,age=a,**out)
    return score(job,d,out)


def summary(rows):
    r=package(rows)
    r['routes']=paired(rows)
    ref=json.loads((ROOT/'slot_signal/realtime.json').read_text('utf8'))['scores']
    for group,s in r['scores'].items():
        for k in ('references','pass5','pass3','floor_count','wrong_xy_only','wrong_both',
                  'changes_joint','p90_m','median_m','missing'):
            assert ref[group]['live'][k]==s['prior'][k]
    for k,m in r['scores']['all'].items():
        print(k,*[m[j] for j in ('pass5','pass3','gain','loss','p90_m','changes_joint')],
              r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],flush=True)
    return r


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/FILTER.md','corridor_bank/model.py',
        'corridor_bank/validate.py','corridor_bank/prepare_lock.json','corridor_bank/prepared.json',
        'motion_bank/model.py','walking_signal/validate.py','route_vote/validate.py')}


def evaluate(fn,workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[]
        for j,r in enumerate(pool.map(fn,jobs())):
            if j%12==0:print('walk',j+1,flush=True)
            rows.append(r)
    return summary(rows)


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    verify(HERE/'validation.json',evaluate(one))
