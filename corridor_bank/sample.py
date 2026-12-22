"""One genuine sensor replay per site for the optional display wrapper."""
import numpy as np
from .realtime import (load,local,assets,observations,inertial,events,file,wifi_packet,YEARS,
                       HERE,ROOT,jobs,verify,checksum)
from .combined import models
from .adapter import AdaptiveTracker
from .controller import steer
from walking_signal.screen import smooth


def one(job):
    if job not in jobs():raise ValueError('Development only')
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
    tracker=AdaptiveTracker(t0=d['start'][0],ref=d['ref'].item(),pressure=o['p'][0],**args)
    result=[]
    base=[]
    for j,now in enumerate(t):
        result.append(tracker.step(now,d['prior'][j],d['v'][j],x[j],ok[j],o['X'][j],o['turn'][j],
                    o['valid'][j],o['p'][j+1],mag[j],radio[j],both[j]))
        base.append(tracker.original)
    r=load(local(job,'refine'))
    e=dict(d,**{k:r[k] for k in ('p','z','active','take')})
    target=models(job,e)['supported']
    q=dict(d,v=e['active'])
    expected=smooth(q,steer(q,target,'adaptive'))
    np.testing.assert_allclose(result,expected,atol=1.e-5,rtol=0.)
    np.testing.assert_allclose(base,r['combined'],atol=1.e-5,rtol=0.)
    return dict(ticks=len(t),max_error=round(float(np.nanmax(abs(np.asarray(result)-expected))),8))


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/adapter.py','corridor_bank/sample.py',
            'corridor_bank/controller_lock.json','corridor_bank/live_lock.json','corridor_bank/controller.json')}


if __name__=='__main__':
    verify(HERE/'sample_lock.json',lock())
    out={}
    for job in jobs():
        if job[2]==0:
            out[job[0]]=one(job)
            print(job[0],out[job[0]],flush=True)
    verify(HERE/'sample.json',out)
