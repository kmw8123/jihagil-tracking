"""Check stability and accuracy with a live correction policy at every time step."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .prepare import (ROOT,HERE,MODES,jobs,load,cache,score,checksum,verify,save,OUT)
from .validate import summary
from .adaptive import replay,VARIANTS


def frames(job,mode):
    old=cache(job,mode)
    return old.with_name(old.stem+'-online.npz')


def one(job):
    out={}
    for mode in MODES:
        d=load(cache(job,mode))
        paths=dict(prior=d['view'])
        changes={}
        for policy in VARIANTS:
            view,paused=replay(d,policy)
            paths[policy]=view
            changes[policy]=paused
        save(frames(job,mode),**paths,**{k+'_wait':a for k,a in changes.items()})
        out[mode]=score(job,d,paths)
    return out


def lock():
    return {n:checksum(ROOT/n) for n in ('gap_control/adaptive.py','gap_control/online.py',
        'gap_control/validation.json','gap_control/validation_lock.json','gap_control/PHASE2.md')}


if __name__=='__main__':
    verify(HERE/'online_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(one,jobs()))
    verify(HERE/'online.json',summary(data))
