"""Compare every half-second step after the frozen proposal model against batch replay."""
import json
import numpy as np
from signal_match.train import observations
from slot_signal.extract import file
from slot_signal.features import events
from .prepare import (cache,load,save,signals,jobs,score,paired,package,display,
                      HERE,ROOT,verify,checksum,ProcessPoolExecutor)
from .live import PathDisplay
from .validate import assets
from .sequence import select,delay
from .correct import variants,regressors

POLICY='slight'


def expected(job,d,base):
    if POLICY in ('slight','half'):
        key,fn='scores',select
    else:
        key,fn='time',variants
    raw=fn(d,base['raw'],load(cache(job,key)))[POLICY]
    return delay(d,display(d,raw))


def weights(yr):
    atlas,trained=assets(yr)
    return atlas,trained if POLICY in ('slight','half') else regressors()


def one(job):
    d=signals(job)
    base=load(cache(job))
    t=d['t']
    atlas,nets=weights(job[0])
    mag,ok=observations(job,t)['field']
    packet=events(load(file(job)),t,atlas.data['keys'])
    live=PathDisplay(d['start'][0],d['ref'].item(),bool(d['pressure']),d['pts'],atlas,nets,POLICY)
    view=np.stack([live.push(now,base['raw'][i],d['delta'][i],d['active'][i],d['prior'][i],
              d['p'][i],d['take'][i],packet[i],mag[i,:3],ok[i]) for i,now in enumerate(t)])
    ref=expected(job,d,base)
    np.testing.assert_allclose(view,ref,rtol=0.,atol=.001,err_msg=str(job))
    np.testing.assert_array_equal(view[:,2],ref[:,2])
    save(cache(job,'best'),view=view)
    return score(job,d,dict(prior=base['view'],live=view)),len(t),float(np.nanmax(abs(view-ref)))


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/replay.py','signal_path/live.py',
              'signal_path/sequence.json','signal_path/correct.json','signal_path/sequence_lock.json',
              'signal_path/correct_lock.json','stable_level/display.py','corridor_bank/live.py')}


if __name__=='__main__':
    verify(HERE/'replay_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for j,r in enumerate(pool.map(one,jobs())):
            if j%10==0:print('stream',j+1,flush=True)
            rows.append(r)
    data=[r[0] for r in rows]
    report=package(data)
    report['routes']=paired(data)
    report['clock']=dict(records=len(rows),ticks=sum(r[1] for r in rows),
        max_error_m=round(max(r[2] for r in rows),8),policy=POLICY)
    print(report['clock'],report['scores']['all']['live'],flush=True)
    which='sequence' if POLICY in ('slight','half') else 'correct'
    orig=json.loads((HERE/(which+'.json')).read_text('utf8'))
    for group,m in report['scores'].items():
        for key in ('pass5','pass3','wrong_xy_only','floor_count','wrong_both','wrong_floor_only',
                    'missing','gain','loss','changes_joint'):
            assert m['live'][key]==orig['scores'][group][POLICY][key]
    verify(HERE/'replay.json',report)
