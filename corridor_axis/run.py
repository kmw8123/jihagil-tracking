"""Ablation with fixed heading selector, speed, floor, radio and display logic."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from step_vector.run import (tasks,inputs,record,variants,vector,stable,correct,grade,
                             collect,xy_options,feats,fuse,infer,weights,ROOT,checksum,verify)
from .map import atlas
from .filter import locate
HERE=Path(__file__).parent

def paths(pair,g,links,s,field,steer):
    a,b=pair
    q,r=[locate(x,g,links,s[3],atlas=field,steer=steer,**xy_options())[0] for x in pair]
    return fuse(q,r,infer(feats(q,r,a,b,g),weights()))

def one(task):
    job,support=task
    if job[1]!='validation':raise ValueError('only validation')
    g,links,o,d,s,a=inputs(job)
    rawlevel=record(job)[2]['floor'] if support is not None else None
    direct=variants(o,d,a)[0]['direct']
    v=vector(direct)
    pair=(d,direct)
    plain={};assisted={}
    route=atlas(job[0])
    for name,field,steer in [('base',None,False),('score',route,False),('steer',route,True)]:
        path=paths(pair,g,links,s,field,steer)
        plain[name]=stable(path,d['t'],s[0],d['ref'],v)
        if support is not None:
            if not np.array_equal(rawlevel,d['floor']):
                path=paths([dict(q,floor=rawlevel) for q in pair],g,links,s,field,steer)
            assisted[name]=stable(correct(path,d,o,g,support),d['t'],s[0],d['ref'],v)
    return grade(job,g,o,d,s,plain,assisted if support is not None else plain)

def manifest():
    return {k:checksum(ROOT/k) for k in ('corridor_axis/filter.py','corridor_axis/map.py',
            'corridor_axis/run.py','corridor_axis/PLAN.md','step_vector/run.py',
            'heading_drift/arbiter.py','heading_drift/rank.npz','heading_drift/stable_validation.json')}

if __name__=='__main__':
    verify(HERE/'lock.json',manifest())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,q in enumerate(pool.map(one,tasks())):
            rows.append(q)
            if i%15==0:print('Processed',i+1,flush=True)
    results,_=collect(rows)
    verify(HERE/'validation.json',results)
