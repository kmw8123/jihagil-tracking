"""Factorial comparison using only development data and predictions from fitted weights."""
import json
import numpy as np
from .validate import load,local,save,score,checksum,verify,HERE,ROOT,evaluate,run,map_index,tracks
from .predict import proposal,fuse,lock as prior_lock
from .prepare import isolated,alternatives
from wifi_history.validate import YEARS,inputs
from heading_rescue.validate import relative,inertial,ablated
from heading_rescue.gap import versions


def heading(job,d,absent):
    # Match the stand-alone gyro experiment, including its registered radio branch.
    o=inertial(job,d)
    raw=relative(o['turn'],abs(d['v']))
    gyro=relative(o['turn'],abs(d['delta']))
    pts,a=ablated(job,d,raw)
    np.testing.assert_array_equal(pts,d['pts'])
    z,ok,v=versions(d['prior'],gyro,pts,a)['hold']
    return z,absent&ok,v


def radio(job,d):
    if job[0] not in YEARS:
        from slot_signal.orbit_eval import observations,missing
        absent=missing(observations(job,d['t'])['field'][1])
        return d,d['out'],absent
    pts,p,a,absent=inputs(job,d,'keep_summary')
    np.testing.assert_array_equal(pts,d['pts'])
    q=dict(d,v=d['delta'])
    base=isolated(q,pts,p)
    z,active,take=base,q['v'],np.zeros(len(p),bool)
    if absent.any():
        target,ok,v=alternatives(q['prior'],q['v'],pts,a)['turn']
        take=absent&ok
        z=np.where(take,target,base)
        active=np.where(take,v,q['v'])
    wifi=tracks(dict(d,v=active),{'wifi':z})['wifi']
    return dict(d,p=p,z=z,active=active,take=take),wifi,absent


def models(job,d):
    h,_,_=run(d,map_index(job[0]))
    a,b,c=proposal(d,load(HERE/'model.npz'))
    return fuse(d['z'],h,a,b,c)


def one(job):
    d=load(local(job))
    e,wifi,absent=radio(job,d)
    old=load(local(job,'position'))
    paths=dict(prior=d['out'],mapped=old['mapped'],net=old['supported'],wifi=wifi)
    first=models(job,e)
    w=tracks(dict(d,v=e['active']),dict(wifi_bank=first['mapped'],wifi_net=first['supported']))
    paths.update(w)
    if absent.any():
        target,take,v=heading(job,d,absent)
        base=isolated(dict(d,v=d['delta']),d['pts'],e['p'])
        e=dict(e,z=np.where(take,target,base),active=np.where(take,v,d['delta']),take=take)
        first=models(job,e)
    paths.update(tracks(dict(d,v=e['active']),dict(hold=e['z'],combined=first['supported'],
              bank=first['mapped'],nearby=first['nearby'],avg=first['avg'])))
    save(local(job,'refine'),p=e['p'],z=e['z'],active=e['active'],take=e['take'],**paths)
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/JOINT.md','corridor_bank/combined.py',
       'corridor_bank/predict_lock.json','corridor_bank/validation_lock.json','corridor_bank/prediction.json',
       'wifi_history/validation_lock.json','wifi_history/validation.json','heading_rescue/gap_lock.json',
       'heading_rescue/gap.json')}


def check(r):
    for fn,name,ref in [('prediction','net','supported'),('prediction','mapped','mapped'),
                        ('../wifi_history/validation','wifi','keep_summary')]:
        original=json.loads((HERE/(fn+'.json')).read_text('utf8'))['scores']
        for yr,rows in r['scores'].items():
            assert rows[name]==original[yr][ref]
    for row in r['scores']['all'].values():
        assert row['floor_count']==675


if __name__=='__main__':
    verify(HERE/'predict_lock.json',prior_lock())
    verify(HERE/'combined_lock.json',lock())
    report=evaluate(one)
    check(report)
    verify(HERE/'combined.json',report)
