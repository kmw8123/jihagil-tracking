"""Remove GPS updates from horizontal prior only. Retain radio and existing floor decisions."""
import json
import numpy as np
from walking_signal.radio import cache,mode
from .prepare import jobs,load,local,HERE,ROOT,checksum,verify,isolated
from .validate import score,evaluate,tracks
from .combined import models


def one(job):
    d=load(local(job))
    r=load(local(job,'refine'))
    gps_off=mode(load(cache(*job,kind='modes')),'field')
    old=d['prior']
    for k in ('v','t'):
        np.testing.assert_array_equal(d[k],gps_off[k])
    prior=np.c_[gps_off['prior'][:,:2],old[:,2]]
    np.testing.assert_array_equal(np.isfinite(prior),np.isfinite(old))
    # The auxiliary gyro and radio fallback uses level availability only.
    z=isolated(dict(d,v=d['delta'],prior=prior),d['pts'],r['p'])
    e=dict(d,prior=prior,z=np.where(r['take'],r['z'],z),p=r['p'],active=r['active'],take=r['take'])
    out=models(job,e)
    paths=tracks(dict(e,v=r['active']),dict(off=out['supported'],off_bank=out['mapped']))
    paths.update(prior=r['prior'],combined=r['combined'])
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/outage.py','corridor_bank/combined.json',
                'corridor_bank/combined_lock.json','walking_signal/radio.py','motion_bank/validate.py')}


if __name__=='__main__':
    verify(HERE/'outage_lock.json',lock())
    r=evaluate(one)
    ref=json.loads((HERE/'combined.json').read_text('utf8'))
    for yr,s in r['scores'].items():
        assert s['combined']==ref['scores'][yr]['combined']
        assert s['off']['floor_count']==s['combined']['floor_count']
    verify(HERE/'outage.json',r)
