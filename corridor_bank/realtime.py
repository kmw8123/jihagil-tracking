"""Compare on-device-style replay to batch predictions before scoring any reference."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from slot_signal.realtime import site
from slot_signal.validate import observations,inertial,events,file
from wifi_history.features import wifi_packet
from wifi_history.fit import YEARS,external
from .export import released
from .live import CorridorTracker
from .prepare import jobs,local,load,checksum,verify,HERE,ROOT
from .validate import score,summary,map_index
from .combined import lock as combined_lock


@lru_cache(None)
def assets(yr):
    models,keys=site(yr)
    args=dict(models,index=map_index(yr),net=load(HERE/'model.npz'),require_current=yr in YEARS)
    if yr in YEARS:
        args['radio']=(released(yr,'keep_summary'),models['base'][1])
        wk=load(external(yr,'keys'))['keys']
    else:
        wk=keys
    return args,wk,keys


def replay(job):
    if job not in jobs():raise ValueError('Development replay only')
    d=load(local(job))
    t=d['t']
    args,wk,keys=assets(job[0])
    inputs=observations(job,t)
    x,ok=inputs['combined']
    mag=inputs['field'][1]
    o=inertial(job,d)
    packets=load(file(job))
    both=events(packets,t,keys)
    radio=events(wifi_packet(packets),t,wk) if job[0] in YEARS else both
    model=CorridorTracker(t0=d['start'][0],ref=d['ref'].item(),pressure=o['p'][0],**args)
    result=np.stack([model.step(now,d['prior'][j],d['v'][j],x[j],ok[j],o['X'][j],o['turn'][j],
            o['valid'][j],o['p'][j+1],mag[j],radio[j],both[j]) for j,now in enumerate(t)])
    expected=load(local(job,'refine'))['combined']
    np.testing.assert_allclose(result,expected,atol=1.e-5,rtol=0.,err_msg=str(job))
    return score(job,d,dict(prior=d['out'],live=result)),len(t),float(np.nanmax(abs(result-expected)))


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/live.py','corridor_bank/realtime.py',
            'corridor_bank/export.py','corridor_bank/release.json','corridor_bank/combined_lock.json',
            'corridor_bank/combined.json','slot_signal/realtime.py','slot_signal/live.py',
            'heading_rescue/stream.py','heading_rescue/live.py','wifi_history/features.py')}


if __name__=='__main__':
    verify(HERE/'combined_lock.json',combined_lock())
    verify(HERE/'live_lock.json',lock())
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,r in enumerate(pool.map(replay,jobs())):
            rows.append(r)
            if j%8==0:print('online',j+1,flush=True)
    data=summary([r[0] for r in rows])
    data['clock']=dict(ticks=sum(r[1] for r in rows),records=len(rows),
                    max_error=round(max(r[2] for r in rows),8))
    ref=json.loads((HERE/'combined.json').read_text('utf8'))
    for yr,v in data['scores'].items():
        assert v['live']==ref['scores'][yr]['combined']
    print(data['clock'],flush=True)
    verify(HERE/'realtime.json',data)
