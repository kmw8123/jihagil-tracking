"""Compare post-display half-second updates against the batch diagnostic."""
import json
import numpy as np
from .audit import HERE,ROOT,verify,checksum,jobs,signals,cache,load,switches,lock as audit_lock
from .validate import score,package,paired
from .display import FloorDisplay
from .policy import debounce


def one(job):
    if job not in jobs():raise ValueError('Validation only')
    d=signals(job)
    prior=load(cache(job))['view']
    pressure=bool(d['pressure'])
    filt=FloorDisplay(pressure)
    view=np.stack([filt.screen(x) for x in prior])
    np.testing.assert_array_equal(view[:,:2],prior[:,:2])
    np.testing.assert_array_equal(view[:,2],debounce(prior[:,2]) if pressure else prior[:,2])
    return score(job,d,dict(prior=prior,delayed=view)),len(prior),switches(view[:,2])


def lock():
    return {k:checksum(ROOT/k) for k in ('stable_level/audit_lock.json','stable_level/audit.json',
            'stable_level/live.py','stable_level/display.py')}


def main():
    verify(HERE/'audit_lock.json',audit_lock())
    verify(HERE/'live_lock.json',lock())
    rows=[one(job) for job in jobs()]
    data=[r[0] for r in rows]
    stats=package(data)
    stats['routes']=paired(data)
    stats['records']=len(rows)
    stats['ticks']=sum(r[1] for r in rows)
    costs=np.sum([r[2] for r in rows],axis=0)
    stats['switches'],stats['returns_10s']=map(int,costs)
    ref=json.loads((HERE/'audit.json').read_text('utf8'))['pressure']['all']
    q=stats['scores']['all']['delayed']
    for k in ('pass5','pass3','changes_joint','floor_count','p90_m','median_m','wrong_both'):
        if ref[k]!=q[k]:raise ValueError('Mismatch in streaming display')
    verify(HERE/'live.json',stats)
    print(stats['ticks'],q['pass5'],q['gain'],q['loss'],stats['switches'],stats['returns_10s'])


if __name__=='__main__':main()
