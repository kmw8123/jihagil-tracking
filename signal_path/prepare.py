"""Rebuild the adaptive controller on 63 development records before any new scoring."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from corridor_bank.prepare import (HERE as PREVIOUS,ROOT,OUT as TEMP,YEARS,jobs,local,save,
                                   load,verify,checksum)
from corridor_bank.validate import run,map_index,score,paired,package
from corridor_bank.predict import proposal,fuse
from corridor_bank.controller import steer,smooth,lock as earlier

HERE=Path(__file__).resolve().parent
OUT=TEMP.parent/'signal_path01'


def cache(job,tag='base'):
    if job not in jobs() or tag not in ('base','scores','mix','best','time'):
        raise ValueError('Needs a development walk')
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Keep data private')
    return OUT/job[0]/f'{job[1]}-{job[2]:03}-{tag}.npz'


def signals(job):
    d=load(local(job))
    r=load(local(job,'refine'))
    d.update({k:r[k] for k in ('p','z','active','take')})
    return d


def display(d,raw):
    q=dict(d,v=d['active'])
    return smooth(q,steer(q,raw,'adaptive'))


def one(job):
    d=signals(job)
    h,trust,age=run(d,map_index(job[0]))
    a,b,c=proposal(d,load(PREVIOUS/'model.npz'))
    raw=fuse(d['z'],h,a,b,c)['supported']
    view=display(d,raw)
    save(cache(job),view=view,raw=raw,h=h,trust=trust,age=age,a=a,b=b,c=c)
    return score(job,d,dict(prior=d['out'],adaptive=view))


def lock():
    return {n:checksum(ROOT/n) for n in ('signal_path/prepare.py','corridor_bank/controller.json',
                'corridor_bank/controller_lock.json','corridor_bank/combined_lock.json',
                'corridor_bank/live_lock.json','corridor_bank/prediction.json')}


def evaluate(fn,workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=[]
        for i,row in enumerate(pool.map(fn,jobs())):
            if i%12==0:print('walk',i+1,flush=True)
            data.append(row)
    r=package(data)
    r['routes']=paired(data)
    ref=json.loads((PREVIOUS/'controller.json').read_text('utf8'))['scores']
    for yr,m in r['scores'].items():
        for key in ('references','pass5','pass3','p90_m','median_m','floor_count','wrong_floor_only',
                    'wrong_xy_only','wrong_both','missing','changes_joint'):
            assert ref[yr]['adaptive'][key]==m['adaptive' if fn==one else 'prior'][key]
    for k,v in r['scores']['all'].items():
        print(k,*[v[a] for a in ('pass5','pass3','changes_joint','gain','loss','p90_m')],
              r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],flush=True)
    return r


if __name__=='__main__':
    verify(PREVIOUS/'controller_lock.json',earlier())
    verify(HERE/'base_lock.json',lock())
    verify(HERE/'base.json',evaluate(one,3))
