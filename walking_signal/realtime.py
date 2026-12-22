"""Replay each public validation session as a stream. No marker positions enter the loop."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import json
import numpy as np
from .navigator import Navigator
from .validate import observations,asset,predfile,load,local,display,HERE,ROOT,YEARS,VAL,verify,checksum
from .screen import smooth
from fix_trust.validate import dest
from motion_bank.validate import mode,grade,collect


def one(job):
    d=load(dest(job))
    model=asset(job[0],'combined')
    x,ok=observations(job,d['t'])['combined']
    live=Navigator(t0=d['start'][0],ref=d['ref'].item(),model=model)
    result=[]
    duration=[]
    for t,plain,level,v,row,ready in zip(d['t'],d['plain'],d['prior'][:,2],d['v'],x,ok,strict=True):
        start=perf_counter_ns()
        result.append(live.step(t,plain[:2],level,v,row,ready))
        duration.append((perf_counter_ns()-start)*1e-6)
    # Only now read verification arrays and then targets.
    a=mode(d,'field')
    a['prior']=np.c_[d['plain'][:,:2],d['prior'][:,2]]
    z=local(a,model[1],load(predfile(job))['combined'])
    expected=smooth(a,display(a,z,True))
    out=np.stack(result)
    np.testing.assert_allclose(out,expected,atol=1e-5,rtol=0.)
    return grade(job,d,dict(prior=out)),duration,round(float(np.nanmax(abs(out-expected))),8)


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/factor_lock.json','walking_signal/factor.json',
           'walking_signal/navigator.py','walking_signal/realtime.py','walking_signal/online_check.json',
           'walking_signal/view_lock.json')}


if __name__=='__main__':
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    verify(HERE/'live_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs)):
            rows.append(r)
            if i%10==0:print('records',i+1,flush=True)
    durations=np.concatenate([r[1] for r in rows])
    print('step ms, p50/p95/max',np.percentile(durations,[50,95,100]))
    stats=collect([r[0] for r in rows])
    ref=json.loads((HERE/'factor.json').read_text('utf8'))
    keys=('references','pass5','pass3','floor_count','missing','median_m','p90_m',
          'jumps_over_3m','wrong_xy_only','wrong_floor_only','wrong_both')
    report={}
    for group,data in stats.items():
        scores=data['all']['prior']
        for f in keys:assert ref['scores'][group]['floor_input'][f]==scores[f]
        sub=[r for r in rows if group in ('all',r[0][0]) or (group=='previous' and r[0][0]!='2018')]
        report[group]=dict(records=len(sub),ticks=sum(len(r[1]) for r in sub),
                        max_abs_delta=round(max(r[2] for r in sub),8),**{k:scores[k] for k in keys})
    print(report['all'])
    verify(HERE/'realtime.json',report)
