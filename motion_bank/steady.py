"""Same clock, same baseline, with and without GNSS. No synthetic positions."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from .physical import post
from .display import movement
from .validate import (HERE,ROOT,load,cache,source,path,mode,grade,success,save,
                       streak,YEARS,VAL,MODES,verify,checksum,collect,geo,atlas,replay)


@lru_cache(None)
def assets(yr):
    return atlas(geo(yr)[0]),load(HERE/'rank.npz')


def one(job):
    a = load(cache(*job))
    index,m = assets(job[0])
    out = {}
    for condition,base in [('normal',load(path(job))),('denied',load(cache(*job,kind='modes')))]:
        for k in MODES:
            d = mode(base,k)
            p = a[k+'_prob']
            if condition=='normal':
                z,cluster = a[k+'_z'],a[k+'_cluster']
            else:
                r,z,_ = replay(d,a[k+'_pts'],p,index,m)
                cluster = r['cluster']
            predicted = post(d,z,cluster,p,k=='combined')
            predicted.update(cluster=cluster,prior=d['prior'])
            out[(condition,k)] = (grade(job,d,predicted),{n:movement(f,d) for n,f in predicted.items()})
    with np.load(source(job),allow_pickle=False) as f:t=f['POSI'][1:,0]
    return out,t


def package(rows,key):
    condition,k = key
    pairs = [(a[key][0],t) for a,t in rows]
    stats = collect([r for r,t in pairs])
    ref = json.loads((HERE/f'display_{k}.json').read_text())
    if condition=='normal':
        for name in ref:
            for q,old in [('cluster','cluster'),('prior','prior'),
                          ('control','capped' if k=='combined' else 'conservative')]:
                assert stats[name]['all'][q]==ref[name]['all'][old],(name,q,old)
    else:
        prev = json.loads((HERE/'outage.json').read_text())[k]
        for name in ['all',*YEARS]:
            for q in ['cluster','prior']:
                for field in ['pass5','pass3','p90_m','floor_count','missing']:
                    assert stats[name]['all'][q][field]==prev[name]['scores'][q][field]
    motion = {}
    for n in stats['all']['all']:
        steps,total,sensor,cap,jumps = sum(a[key][1][n] for a,t in rows)
        motion[n] = dict(steps=int(steps),shown_m=round(float(total),1),imu_m=round(float(sensor),1),
                         ratio=round(float(total/sensor),4),cap_or_more_pct=round(100*float(cap/steps),2),
                         jumps=int(jumps))
        assert int(jumps)==stats['all']['all'][n]['jumps_over_3m']==0
    return dict(scores=stats,motion=motion,streaks=streak(pairs))


def signature():
    return {n:checksum(HERE/n) for n in ('STEADY.md','physical.py','steady.py','model.py',
            'display_combined.json','display_field.json','outage_score_lock.json','outage.json')}


if __name__=='__main__':
    verify(HERE/'steady_lock.json',signature())
    jobs = [(y,'validation',i) for y in YEARS for i in range(VAL[y])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one,jobs))
    for key in rows[0][0]:
        stats = package(rows,key)
        print(key,[(n,x['pass5'],x['pass3'],x['p90_m'],stats['motion'][n]['ratio'])
                   for n,x in stats['scores']['all']['all'].items()])
        verify(HERE/('steady_'+'_'.join(key)+'.json'),stats)
