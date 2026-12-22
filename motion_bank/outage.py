"""Mask all GNSS updates before both inertial particle filters and the heading ranker."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from signal_match.baseline import (tasks,inputs,variants,vector,stable,correct,xy_options,feats,
        fuse,infer,weights,record,atlas,locate,path)
from .prepare import save,cache,load,verify,HERE,checksum


def remove_fixes(d):
    return dict(d,gps=np.full_like(d['gps'],np.nan))


def make(task):
    job,support = task
    dest = cache(*job,kind='modes')
    g,links,o,d,start,a = inputs(job)
    count = int(np.isfinite(d['gps']).all(axis=1).sum())
    d = remove_fixes(d)
    direct = variants(o,d,a)[0]['direct']
    steps = vector(direct)
    field = atlas(job[0])
    def track(f):
        c,e = [dict(q,floor=f) for q in (d,direct)]
        p,q = [locate(s,g,links,start[3],atlas=field,**xy_options())[0] for s in (c,e)]
        return fuse(p,q,infer(feats(p,q,c,e,g),weights()))
    plain = track(d['floor'])
    prev = plain
    if support is not None:
        initial = record(job)[2]['floor']
        if not np.array_equal(initial,d['floor']):prev = track(initial)
        prev = correct(prev,d,o,g,support)
    data = dict(t=d['t'],ref=d['ref'],start=start,origin=g['origin'],v=steps,
                pressure=bool(np.isfinite(o['p'][0])),removed=count)
    source = load(path(job))
    for k,q in [('plain',plain),('prior',prev)]:
        data[k] = stable(q,d['t'],start[0],d['ref'],steps)
        np.testing.assert_array_equal(source[k][:,2],data[k][:,2])
        if count==0:np.testing.assert_array_equal(source[k],data[k])
    np.testing.assert_array_equal(source['v'],steps)
    save(dest,**data)
    return count


if __name__=='__main__':
    verify(HERE/'outage_lock.json',{f:checksum(HERE/f) for f in ('OUTAGE.md','outage.py','fit_lock.json')})
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(make,tasks()))
    print('Recordings, with updates, total fixes:',len(rows),sum(v>0 for v in rows),sum(rows))
