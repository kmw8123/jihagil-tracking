"""Compare the current-step recovery with the batch implementation on natural outages."""
import numpy as np
from .gap_eval import (step,inputs,inertial,ablated,relative,tracks,score,isolated,observations,
                       lock as gap_lock,HERE,ROOT,checksum,verify,jobs,missing,versions)
from .validate import assets,events,load,file,target
from slot_signal.export import verify_asset
from .live import RescueRadio


def one(job):
    if job not in jobs():raise ValueError('Development only')
    d,q=step(job)
    gyro=inertial(job,d)['turn']
    v=relative(gyro,abs(q['v']))
    pts,a=ablated(job,d,relative(gyro,abs(d['v'])))
    z,ok,delta=versions(q['prior'],v,pts,a)['hold']
    mag=observations(job,d['t'])['field'][1]
    on=ok&missing(mag)
    _,keys=assets(job[0])
    entry=events(load(file(job)),d['t'],keys)
    tracker=RescueRadio((verify_asset(job[0],'orbit'),pts),d['start'][0])
    rows=[tracker.step(*row) for row in zip(d['t'],d['prior'][:,2],gyro,abs(d['v']),abs(q['v']),
                                             entry,mag,strict=True)]
    z1,on1,delta1=map(np.array,zip(*rows))
    np.testing.assert_array_equal(on1,on)
    for x,y in ((z1,z),(delta1,delta)):
        np.testing.assert_allclose(x[on],y[on],atol=1.e-5,rtol=0.)
    cells,p,_,_=inputs(job,d)
    base=isolated(q,cells,p)
    def output(zz,vv):
        d1=dict(q,v=np.where(on,vv,q['v']))
        return tracks(d1,{'prior':np.where(on,zz,base)})['prior']
    ref=output(z,delta)
    actual=output(z1,delta1)
    np.testing.assert_allclose(ref,actual,atol=1.e-5,rtol=0.)
    result=score(job,d,{'prior':actual})[0][2]['prior']
    return dict(ticks=len(z),active=int(on.sum()),max_screen_error=round(float(np.nanmax(abs(ref-actual))),9),
                markers=len(result),pass5=int(((result[:,0]<=5)&(result[:,1]==1)).sum()))


def lock():
    return {k:checksum(ROOT/k) for k in ('heading_rescue/gap_lock.json','heading_rescue/gap.json',
           'heading_rescue/live.py','heading_rescue/stream.py','heading_rescue/online.py',
           'slot_signal/export.py','walking_signal/stream.py')}


def main():
    verify(HERE/'gap_lock.json',gap_lock())
    verify(HERE/'online_lock.json',lock())
    rows=[]
    for job in jobs():
        with np.load(target(job),allow_pickle=False) as aux:
            if len(aux['MAGN']):continue
        rows.append(one(job))
    result={k:sum(r[k] for r in rows) for k in ('ticks','active','markers','pass5')}
    result.update(traces=len(rows),max_screen_error=max(r['max_screen_error'] for r in rows))
    verify(HERE/'online.json',result)
    print(result)


if __name__=='__main__':main()
