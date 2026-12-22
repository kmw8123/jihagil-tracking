"""Recompute all development paths from model inputs, never loading saved output trajectories."""
import json
import numpy as np
from .gap_eval import (step,inputs,inertial,relative,tracks,score,isolated,
                       HERE,ROOT,checksum,verify,jobs,versions,ablated)
from .validate import package,paired
from .online import lock as online_lock


def replay(job):
    if job not in jobs():raise ValueError('Development only')
    d,q=step(job)
    pts,p,backup,absent=inputs(job,d)
    base=isolated(q,pts,p)
    n=0
    if absent.any():
        o=inertial(job,d)
        g,a=ablated(job,d,relative(o['turn'],abs(d['v'])))
        np.testing.assert_array_equal(g,pts)
        radio=versions(q['prior'],relative(o['turn'],abs(q['v'])),pts,a)['hold']
        newer,ready,delta=radio
        take=absent&ready
        n=int(take.sum())
        value=np.where(take,newer,base)
        vel=np.where(take,delta,q['v'])
        baseline=versions(q['prior'],q['v'],pts,backup)['immediate']
        z,ok,v=baseline
        active=absent&ok
        z=np.where(active,z,base)
        v=np.where(active,v,q['v'])
    else:
        value=z=base
        vel=v=q['v']
    paths=tracks(dict(q,v=v),dict(prior=z))
    paths.update(tracks(dict(q,v=vel),dict(hold=value)))
    return score(job,d,paths),len(q['t']),n


def lock():
    return {k:checksum(ROOT/k) for k in ('heading_rescue/replay.py','heading_rescue/online_lock.json',
        'heading_rescue/online.json','slot_signal/orbit.py','slot_signal/orbit_eval.py',
        'slot_signal/validate.py','slot_signal/features.py','route_vote/validate.py')}


def main():
    verify(HERE/'online_lock.json',online_lock())
    verify(HERE/'replay_lock.json',lock())
    rows=[]
    for i,job in enumerate(jobs(),1):
        rows.append(replay(job))
        if i%10==0:print(i,flush=True)
    scored=[r for r,_,_ in rows]
    stats=package(scored)
    stats['routes']=paired(scored)
    ref=json.loads((HERE/'gap.json').read_text('utf8'))['normal']
    for k in ('prior','hold'):
        for split,records in stats['scores'].items():
            np.testing.assert_equal(records[k],ref['scores'][split][k])
        for group in ('routes','motion'):
            np.testing.assert_equal(stats[group][k],ref[group][k])
    result=dict(records=len(rows),ticks=sum(r[1] for r in rows),active=sum(r[2] for r in rows),
                scores=stats['scores']['all'],routes=stats['routes'],motion=stats['motion'])
    verify(HERE/'replay.json',result)
    print(result['records'],result['ticks'],result['active'],result['scores']['hold']['pass5'])


if __name__=='__main__':main()
