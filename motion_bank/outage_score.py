"""Evaluate the identical development times with all GNSS fixes removed."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from .validate import (HERE,ROOT,load,save,cache,source,path,mode,replay,grade,success,
                       geo,atlas,alternatives,streak,YEARS,VAL,MODES,verify,checksum)
from paired.score import tables


@lru_cache(None)
def assets(yr):
    return (atlas(geo(yr)[0]),load(ROOT/'signal_match/gate.npz'),load(HERE/'rank.npz'))


def one(job):
    a = load(cache(*job))
    d = load(cache(*job,kind='modes'))
    index,gate,rank = assets(job[0])
    scores = {}
    for key in MODES:
        r = mode(d,key)
        pts,p = a[key+'_pts'],a[key+'_prob']
        alt = alternatives(r,pts,p,gate)
        tracks,_,_ = replay(r,pts,p,index,rank)
        tracks.update(prior=r['prior'],greedy=alt['greedy'],blend=alt['blend'])
        for name,z in tracks.items():
            np.testing.assert_array_equal(z[:,2],a[key+'_'+name][:,2])
            if not d['removed'].item():np.testing.assert_array_equal(z,a[key+'_'+name])
        # Both original and replayed trajectories are immutable before scoring.
        scores[key] = grade(job,d,dict(tracks,**{'normal_'+name:a[key+'_'+name] for name in tracks}))
    with np.load(source(job),allow_pickle=False) as f:t=f['POSI'][1:,0]
    return job[0],d['removed'].item(),scores,t


def build(rows,key):
    original = json.loads((HERE/(key+'.json')).read_text())
    groups = {yr:[r for r in rows if r[0]==yr] for yr in YEARS}
    groups.update(all=rows,with_gps=[r for r in rows if r[1]],no_gps=[r for r in rows if not r[1]])
    result = {}
    for name,q in groups.items():
        if not q:continue
        out = {}
        for kind in ('prior','greedy','blend','best','cluster'):
            def score(n):return np.vstack([r[2][key][2][n] for r in q])
            errors = score(kind)
            ref = score('normal_'+kind)
            if name in original:
                for k,v in tables(ref).items():assert original[name]['all'][kind][k]==v
            normal = success(ref)
            current = success(errors)
            existing = success(score('greedy'))
            out[kind] = dict(**tables(errors),with_original_gps=int(normal.sum()),
                             lost_after_mask=int((~current&normal).sum()),
                             gained_after_mask=int((current&~normal).sum()),
                             loss_vs_masked_greedy=int((~current&existing).sum()),
                             gain_vs_masked_greedy=int((current&~existing).sum()))
        result[name] = dict(scores=out,recordings=len(q),removed_updates=sum(r[1] for r in q))
    result['streaks'] = streak([(r[2][key],r[3]) for r in rows])
    return result


def lock():
    return {k:checksum(HERE/k) for k in ('outage.py','OUTAGE.md','outage_score.py','validation_lock.json',
                                         'combined.json','field.json','outage_lock.json')}


if __name__=='__main__':
    verify(HERE/'outage_score_lock.json',lock())
    jobs = [(y,'validation',i) for y in YEARS for i in range(VAL[y])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one,jobs))
    report = {k:build(rows,k) for k in MODES}
    for k,row in report.items():
        print(k,[(n,m['pass5'],m['pass3'],m['p90_m']) for n,m in row['all']['scores'].items()])
    verify(HERE/'outage.json',report)
