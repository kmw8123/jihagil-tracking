"""Reproduce 'keep_summary' with half-second inputs and the unchanged live tracker."""
import numpy as np
from slot_signal.live import SurveyTracker
from slot_signal.validate import inertial,events,assets
from .validate import (step,jobs,observations,file,load,inputs,weights,YEARS,
                       replay,ROOT,HERE,verify,checksum)
from .features import wifi_packet


def site(yr):
    base,keys = assets(yr)
    if yr not in YEARS:
        from slot_signal.orbit_eval import orbit_model
        return dict(base=base['prior'],radio=base['full'],backup=orbit_model(yr)),keys
    m,wifi = weights(yr)
    return dict(base=base['prior'],radio=m['keep_summary'],backup=m['orbit']),wifi


def one(job):
    if job not in jobs() or job[0] not in YEARS:
        raise ValueError('Development replay for BLE sites only')
    d,q = step(job)
    t = d['t']
    models,keys = site(job[0])
    obs = observations(job,t)
    x,ok = obs['combined']
    mag = obs['field'][1]
    o = inertial(job,d)
    event = events(wifi_packet(load(file(job))),t,keys)
    live = SurveyTracker(t0=d['start'][0],ref=d['ref'].item(),pressure=o['p'][0],
                         **models,policy='turn')
    out = np.vstack([live.step(time,d['prior'][j],d['v'][j],x[j],ok[j],o['X'][j],
            o['turn'][j],o['valid'][j],o['p'][j+1],mag[j],event[j]) for j,time in enumerate(t)])
    expected = replay(q,*inputs(job,d,'keep_summary'))
    np.testing.assert_allclose(out,expected,rtol=0.,atol=1.e-5)
    return len(t),float(np.nanmax(abs(out-expected)))


def lock():
    return {n:checksum(ROOT/n) for n in ('wifi_history/summary_stream.py','wifi_history/validation.json',
            'wifi_history/validation_lock.json','slot_signal/live.py',
            'walking_signal/stream.py','vertical_stride/stream.py')}


if __name__=='__main__':
    verify(HERE/'summary_stream_lock.json',lock())
    data = {}
    for yr in YEARS:
        results = []
        for i,job in enumerate(j for j in jobs() if j[0]==yr):
            results.append(one(job))
            if i%5==0:print(yr,'replays',i+1,flush=True)
        data[yr] = dict(records=len(results),ticks=sum(n for n,_ in results),
                        max_error=round(max(e for _,e in results),8))
        print(yr,data[yr],flush=True)
    verify(HERE/'summary_stream.json',data)
