"""Cache previous predictions. No actual validation marker after the start is read here."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step_vector.run import (tasks,inputs,variants,vector,stable,correct,
                             xy_options,feats,fuse,infer,weights,record)
from corridor_axis.map import atlas
from corridor_axis.soft import locate
from .extract import target,STORE


def path(job):
    target(job)
    yr,part,i = job
    if part!='validation': raise ValueError('Development only')
    return STORE/yr/f'motion-{i:03}.npz'


def one(task):
    job,support = task
    dest = path(job)
    if dest.exists():return
    g,links,o,d,s,a = inputs(job)
    other = variants(o,d,a)[0]['direct']
    v = vector(other)
    route = atlas(job[0])
    def track(k):
        c,e = [dict(q,floor=k) for q in (d,other)]
        p,q = [locate(x,g,links,s[3],atlas=route,**xy_options())[0] for x in (c,e)]
        return fuse(p,q,infer(feats(p,q,c,e,g),weights()))
    base = track(d['floor'])
    prev = base
    if support is not None:
        rawlevel = record(job)[2]['floor']
        if not np.array_equal(rawlevel,d['floor']):prev=track(rawlevel)
        prev = correct(prev,d,o,g,support)
    raw = dict(t=d['t'],ref=d['ref'],start=s,origin=g['origin'],v=v,raw=base,
               pressure=bool(np.isfinite(o['p'][0])))
    for k,q in [('plain',base),('prior',prev)]:
        raw[k] = stable(q,d['t'],s[0],d['ref'],v)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez(f,**raw)
    tmp.replace(dest)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,_ in enumerate(pool.map(one,tasks())):
            if i%10==0: print(i+1,flush=True)
