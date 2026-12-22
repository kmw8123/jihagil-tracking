"""Causal release after level changes and recomputed local floor evidence on the final screen."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import numpy as np
from landing_context.validate import train as floor_bank
from landing_context.corroborated import floor_evidence
from gap_control.ledger import returns
from .validate import (jobs,cache,output,trial,MODES,HERE,ROOT,save,load,checksum,verify,
                       proposals,frames,score,summarize,replay)
from .compare import path as alternative


class LocalMix:
    def __init__(self):
        self.last=None
        self.age=0

    def step(self,level,base,learned,skip):
        if not np.isfinite(level) or self.last!=level:
            self.age=0
            self.last=level
        self.age+=1
        if skip or not np.isfinite(level):return base,base,base
        u=learned-base
        ramp=min(1.,max(0.,(self.age-4)/12.))
        taper=min(1.,max(0.,(8.-abs(u))/4.))
        return (base+(.4*ramp*u if abs(u)<=5. else 0j),
                base+.5*ramp*taper*u,base+.7*ramp*taper*u)


def mix(d,q):
    s=LocalMix()
    memory=proposals(d,q)['memory']
    args=zip(d['prior'][:,2],d['z'],memory,d['take'],strict=True)
    return dict(zip(('ramp','fade','strong'),map(np.asarray,zip(*(s.step(*a) for a in args))),strict=True))


def corrected(job,d,b):
    if job[0]!='2022' or bool(d['pressure']):return b.copy()
    levels=floor_evidence(job,d,b,floor_bank(job[0])[0])
    return np.c_[b[:,:2],levels]


def one(job):
    data={}
    costs={}
    for mode in MODES:
        d=load(cache(job,mode))
        prev=load(trial(job,mode))
        a=load(trial(job,mode,'alternative'))
        paths=dict(prior=prev['prior'],near=prev['near'],heading=a['heading_near'],extra=a['extra_near'])
        for k,z in mix(d,load(output(job,mode))).items():
            paths[k]=replay(dict(d,z=z),'selective')[0]
        for p in paths.values():np.testing.assert_array_equal(p[:,2],paths['prior'][:,2])
        if mode=='full':
            # The local Wi-Fi floor map is not provided in the two restricted profiles.
            for k,b in list(paths.items()):
                p=corrected(job,d,b)
                paths[k+'_floor']=p
                costs[k+'_floor']=Counter(returns(p[:,2]))
            costs['prior']=Counter(returns(paths['prior'][:,2]))
        save(trial(job,mode,'final'),**paths)
        data[mode]=score(job,d,paths)
    return data,costs


def report(rows):
    r=summarize([row[0] for row in rows])
    base=json.loads((ROOT/'landing_context/corroborated.json').read_text('utf8'))
    for yr,table in r['full']['scores'].items():
        assert table['prior_floor']==base['scores'][yr]['evidence']
    c={}
    for k in rows[0][1]:
        sums=Counter()
        for _,row in rows:sums.update(row[k])
        c[k]=dict(sums)
    r['full']['switches']=c
    print(c)
    return r


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/joint.py','route_lattice/JOINT.md',
         'route_lattice/validation.json','route_lattice/compare.json','route_lattice/validation_lock.json',
         'route_lattice/compare_lock.json','landing_context/lock.json','landing_context/corroborated.py',
         'landing_context/corroborated.json','landing_context/guard.py','landing_context/model.py')}


if __name__=='__main__':
    verify(HERE/'joint_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs()))
    verify(HERE/'joint.json',report(rows))
