"""Start at known locations and compare the complete streaming adapter with batch results."""
import numpy as np
from corridor_bank.realtime import assets,observations,inertial,events,file,wifi_packet,YEARS
from .prepare import HERE,ROOT,jobs,signals,cache,load,verify,checksum,ProcessPoolExecutor
from .replay import weights,POLICY,expected
from .live import StationWalker


def one(job):
    d=signals(job)
    t=d['t']
    args,wk,keys=assets(job[0])
    inputs=observations(job,t)
    x,ok=inputs['combined']
    mag=inputs['field'][1]
    o=inertial(job,d)
    packets=load(file(job))
    both=events(packets,t,keys)
    radio=events(wifi_packet(packets),t,wk) if job[0] in YEARS else both
    atlas,nets=weights(job[0])
    extra=events(packets,t,atlas.data['keys'])
    tracker=StationWalker(t0=d['start'][0],ref=d['ref'].item(),pressure=o['p'][0],
        atlas=atlas,offset_models=nets,policy=POLICY,**args)
    result=[]
    for j,now in enumerate(t):
        result.append(tracker.step(now,d['prior'][j],d['v'][j],x[j],ok[j],o['X'][j],o['turn'][j],
                    o['valid'][j],o['p'][j+1],mag[j],radio[j],both[j],extra[j]))
    ref=expected(job,d,load(cache(job)))
    np.testing.assert_allclose(result,ref,atol=.001,rtol=0.,err_msg=str(job))
    return dict(ticks=len(t),max_error_m=round(float(np.nanmax(abs(np.asarray(result)-ref))),8))


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/sample.py','signal_path/replay_lock.json',
          'corridor_bank/live_lock.json','corridor_bank/realtime.py')}


if __name__=='__main__':
    verify(HERE/'sample_lock.json',lock())
    # First record in each venue plus every record with a natural direction loss.
    selected=[job for job in jobs() if job[2]==0 or signals(job)['take'].any()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,selected))
    report=dict(records=len(rows),ticks=sum(r['ticks'] for r in rows),
                max_error_m=max(r['max_error_m'] for r in rows),walks=rows)
    verify(HERE/'sample.json',report)
    print(report)
