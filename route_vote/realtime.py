"""Rerun the selected development controller one observation at a time."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .stream import Tracker
from .follow import (record,inertial,apply_guard,load_config,observations,models,
        likelihood,causal,jobs,dense,isolated,verify,HERE,ROOT,checksum)
from .validate import tracks
from survey_align.export import release

from motion_bank.validate import grade,collect


def chosen():
    return 'step_align'


def one(job):
    d,_,_=record(job)
    model=release(job[0]),models(job[0])['align'][1]
    x,ok=observations(job,d['t'])['combined']
    o=inertial(job,d)
    live=Tracker(t0=d['start'][0],ref=d['ref'].item(),model=model,pressure=o['p'][0])
    path=[]
    for j,t in enumerate(d['t']):
        row=live.step(t,d['prior'][j],d['v'][j],x[j],ok[j],
            o['X'][j],o['turn'][j],o['valid'][j],o['p'][j+1])
        path.append(row)
    out=np.stack(path)
    pts,p=likelihood(model,(causal(x,d['v'],'combined'),ok))
    q=dict(d,v=apply_guard(o,d['v'],*load_config()))
    expected=tracks(q,{'selected':isolated(q,pts,p)})['selected']
    np.testing.assert_allclose(out,expected,atol=1.e-5,rtol=0.)
    return grade(job,d,dict(prior=out)),len(out),round(float(np.nanmax(abs(out-expected))),8)


def lock():
    return {k:checksum(ROOT/k) for k in ('route_vote/display.json','route_vote/display_lock.json',
        'survey_align/release.json','route_vote/realtime.py','route_vote/stream.py','walking_signal/stream.py','vertical_stride/stream.py')}


if __name__=='__main__':
    verify(HERE/'live_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs())):
            rows.append(r)
            if i%10==0:print('records',i+1,flush=True)
    stats=collect([r[0] for r in rows])
    ref=json.loads((HERE/'follow.json').read_text('utf8'))
    keys=('references','pass5','pass3','floor_count','missing','median_m','p90_m',
          'jumps_over_3m','wrong_xy_only','wrong_floor_only','wrong_both','changes_joint')
    report={}
    for group,data in stats.items():
        scores=data['all']['prior']
        for f in keys:assert ref['scores'][group][chosen()][f]==scores[f]
        sub=[r for r in rows if group in ('all',r[0][0]) or (group=='previous' and r[0][0]!='2018')]
        report[group]=dict(records=len(sub),ticks=sum(r[1] for r in sub),
                        max_abs_delta=round(max(r[2] for r in sub),8),**{k:scores[k] for k in keys})
    print(report['all'])
    verify(HERE/'realtime.json',report)
