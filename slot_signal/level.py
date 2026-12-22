"""Joint evidence for early floor changes. The original estimate is retained on uncertainty."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from level_evidence.validate import configure
from level_evidence.timing import update
from .orbit_eval import inputs,alternatives
from .validate import (score,package,paired,verify,checksum,HERE,ROOT,step,jobs,
            tracks,isolated,load,file,observations,inertial)


def confirm(level,early,pts,prob):
    # Candidate steps must be supported by signal probability on the target level for 2s.
    if prob.shape!=(len(level),len(pts)) or len(level)!=len(early):raise ValueError('Time mismatch')
    primary=level.copy()
    extended=level.copy()
    pending=np.nan
    seen=hold=back=0
    for i,(base,dest) in enumerate(zip(level,early,strict=True)):
        if not np.isfinite(base) or not i or level[i-1]!=base:
            pending=np.nan
            seen=hold=back=0
            continue
        if not hold and (dest==base or not np.isfinite(dest)):
            seen=0
            continue
        if not hold and pending!=dest:
            pending=dest
            seen=0
        old=prob[i,pts[:,2]==base].sum()
        new=prob[i,pts[:,2]==pending].sum()
        valid=new>=.55 and new-old>=.25
        seen=seen+1 if valid else 0
        if not hold and seen>=4:
            hold=20
            back=0
        if hold:
            back=back+1 if old>new else 0
            if back>=4:
                seen=hold=0
                continue
            hold-=1
            extended[i]=pending
            if dest==pending:primary[i]=pending
    return primary,extended


def one(job):
    d,q=step(job)
    out=load(file(job,'shift'))['turn']
    result={k:out for k in ('prior','motion','confirm','extend')}
    level=q['prior'][:,2]
    key,models=configure()
    if job[0]=='2022' and not bool(d['pressure']):
        x=observations(job,d['t'])['combined'][0]
        early=update(job[0],False,level,inertial(job,d),x,{key:models[key]})[key]
        pts,p,a,absent=inputs(job,d)
        direct,held=confirm(level,early,pts,p)
        for k,b in [('motion',early),('confirm',direct),('extend',held)]:
            if np.array_equal(b,level,equal_nan=True):continue
            new=dict(q,prior=np.c_[q['prior'][:,:2],b])
            z=isolated(new,pts,p)
            if absent.any():
                y,ok,v=alternatives(new['prior'],q['v'],pts,a)['turn']
                take=ok&absent
                z=np.where(take,y,z)
                new['v']=np.where(take,v,q['v'])
            result[k]=tracks(new,{k:z})[k]
    switches={k:int(np.count_nonzero(np.diff(v[:,2]))) for k,v in result.items()}
    return score(job,d,result),switches


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/LEVEL.md','slot_signal/level.py',
       'slot_signal/orbit.json','level_evidence/timing_validation.json','level_evidence/timing_lock.json')}


if __name__=='__main__':
    verify(HERE/'level_lock.json',lock())
    with ProcessPoolExecutor(max_workers=1) as pool:rows=list(pool.map(one,jobs()))
    data=[r[0] for r in rows]
    report=package(data)
    report['routes']=paired(data)
    report['switches']={k:sum(r[1][k] for r in rows) for k in rows[0][1]}
    ref=json.loads((HERE/'orbit.json').read_text('utf8'))['scores']
    for yr,v in report['scores'].items():
        for key in ('pass5','pass3','floor_count','wrong_xy_only','wrong_both','changes_joint','p90_m'):
            assert v['prior'][key]==ref[yr]['turn'][key]
    for k,r in report['scores']['all'].items():
        print(k,r['floor_count'],r['pass5'],r['pass3'],r['changes_joint'],r['gain'],r['loss'],report['switches'][k])
    verify(HERE/'level.json',report)
