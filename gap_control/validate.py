"""Pair three signal conditions with identical measurements, labels and marker clocks."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .prepare import HERE,ROOT,cache,MODES,jobs,load,score,package,paired,verify,checksum
from .policy import track


def one(job):
    net=load(HERE/'model.npz')
    out={}
    for mode in MODES:
        d=load(cache(job,mode))
        paths=track(d,net)
        out[mode]=score(job,d,paths)
    return out


def summary(rows):
    base=json.loads((HERE/'base.json').read_text('utf8'))
    result={}
    for mode in MODES:
        data=[row[mode] for row in rows]
        r=package(data)
        r['routes']=paired(data)
        for yr,m in r['scores'].items():
            prev=base['scores'][yr]['prior' if mode=='full' else mode]
            for k in ('references','pass5','pass3','p90_m','median_m','floor_count',
                      'wrong_floor_only','wrong_xy_only','wrong_both','missing','changes_joint'):
                assert prev[k]==m['prior'][k],(mode,yr,k)
        for k,v in r['scores']['all'].items():
            print(mode,k,*[v[a] for a in ('pass5','pass3','changes_joint','gain','loss','p90_m')],
                  r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],flush=True)
        result[mode]=r
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('gap_control/base.json','gap_control/base_lock.json',
         'gap_control/training.json','gap_control/fit_lock.json','gap_control/model.npz',
         'gap_control/policy.py','gap_control/validate.py','gap_control/PLAN.md',
         'corridor_bank/controller.py','walking_signal/screen.py','stable_level/display.py')}


if __name__=='__main__':
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs()))
    verify(HERE/'validation.json',summary(rows))
