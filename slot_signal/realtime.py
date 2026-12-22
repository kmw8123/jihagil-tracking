"""Verify per-tick parity end to end from motion and received feature rows, never validation labels."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from survey_align.export import release
from .export import verify_asset
from .live import SurveyTracker
from .validate import (HERE,ROOT,load,assets,verify,checksum,file,jobs,record,inertial,observations,events,score,package,paired)


@lru_cache(None)
def site(yr):
    w,keys=assets(yr)
    centers=w['prior'][1]
    return dict(base=(release(yr),centers),radio=(verify_asset(yr,'full'),centers),
                backup=(verify_asset(yr,'orbit'),centers)),keys


def replay(job):
    if job not in jobs():raise ValueError('Development only')
    d,_,_=record(job)
    models,keys=site(job[0])
    inputs=observations(job,d['t'])
    x,ok=inputs['combined']
    mag=inputs['field'][1]
    o=inertial(job,d)
    entry=events(load(file(job)),d['t'],keys)
    tracker=SurveyTracker(t0=d['start'][0],ref=d['ref'].item(),pressure=o['p'][0],**models,policy='turn')
    out=[]
    for j,t in enumerate(d['t']):
        z=tracker.step(t,d['prior'][j],d['v'][j],x[j],ok[j],o['X'][j],
                 o['turn'][j],o['valid'][j],o['p'][j+1],mag[j],entry[j])
        out.append(z)
    out=np.stack(out)
    expected=load(file(job,'shift'))['turn']
    np.testing.assert_allclose(out,expected,atol=1.e-5,rtol=0.)
    prior=load(file(job,'prediction'))['prior']
    result=score(job,d,dict(prior=prior,live=out))
    return result,len(out),float(np.nanmax(abs(out-expected)))


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/orbit.json','slot_signal/orbit_lock.json',
          'slot_signal/release.json','slot_signal/export.py','slot_signal/live.py',
          'slot_signal/realtime.py','walking_signal/stream.py','vertical_stride/stream.py')}


if __name__=='__main__':
    verify(HERE/'live_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(replay,jobs())):
            rows.append(r)
            if i%10==0:print(i+1,flush=True)
    data=[r[0] for r in rows]
    report=package(data)
    report['routes']=paired(data)
    report['clock']=dict(ticks=sum(r[1] for r in rows),records=len(data),
                    max_error=round(max(r[2] for r in rows),8))
    ref=json.loads((HERE/'orbit.json').read_text('utf8'))['scores']
    for group,results in report['scores'].items():
        for key in ('pass5','pass3','floor_count','p90_m','median_m','changes_joint','missing','jumps_over_3m'):
            assert ref[group]['turn'][key]==results['live'][key]
    print(report['clock'],report['scores']['all']['live'])
    verify(HERE/'realtime.json',report)
