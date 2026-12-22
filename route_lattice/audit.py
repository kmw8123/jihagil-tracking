"""After freezing every prediction, compare marker-level losses and cumulative availability."""
from collections import Counter
import numpy as np
from route_vote.audit import source,clock
from .joint import mix
from .validate import cache,trial,load,output,jobs,MODES,HERE,ROOT,checksum,verify


def one(job,mode):
    d=load(cache(job,mode))
    q=load(output(job,mode))
    views=load(trial(job,mode,'final'))
    before=views['prior']
    after=views['ramp_floor' if mode=='full' else 'ramp']
    goal=mix(d,q)['ramp']
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    ok=after[i,2]==y[1:,3]
    old=(before[i,2]==y[1:,3])&(abs(before[i,0]+1j*before[i,1]-true)<=5.)
    dist=abs(after[i,0]+1j*after[i,1]-true)
    good=ok&(dist<=5.)
    target=abs(goal[i]-true)<=5.
    available=(abs(q['z'][i]-true[:,None])<=5.)&(q['w'][i]>0.)
    eligible=available.any(1)
    majority=(available*q['w'][i]).sum(1)>.5
    missed=ok&~good
    change=np.diff(y[:,3])!=0
    only=missed&~target
    current=after[:,0]+1j*after[:,1]
    prev=np.maximum(0,i-4)
    s=np.cumsum(d['active'])
    fast=abs(current[i]-current[prev]-(s[i]-s[prev]))>2.
    flags=dict(all=np.ones(len(i),bool),same=~change,change=change,hand=np.full(len(i),job[0] in ('2018','2019')),
       new_error=old&~good,recovered=good&~old,wrong_xy=missed,wrong_level=~ok,
       late=missed&target,wrong_target=only,disagree=fast,pressure_missing=np.full(len(i),not bool(d['pressure'])))
    def record(mask):
        m=mask&ok
        return Counter(count=int(mask.sum()),same_level=int(m.sum()),before=int((mask&old).sum()),
           pass5=int((mask&good).sum()),pass3=int((m&(dist<=3.)).sum()),
           horizontal=int((mask&(dist<=5.)).sum()),target=int((m&target).sum()),
           has_candidate=int((m&eligible).sum()),majority=int((m&majority).sum()),
           within7=int((m&(dist<=7.)).sum()),over15=int((m&(dist>15.)).sum()),
           gyro=int((mask&d['take'][i]).sum()))
    return {k:record(v) for k,v in flags.items()}


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/audit.py','route_lattice/joint.json',
          'route_lattice/joint_lock.json','signal_integrity/audit.json')}


if __name__=='__main__':
    verify(HERE/'audit_lock.json',lock())
    report={}
    for mode in MODES:
        counters={}
        for job in jobs():
            for k,v in one(job,mode).items():counters.setdefault(k,Counter()).update(v)
        report[mode]={k:dict(q) for k,q in counters.items()}
        print(mode,counters['all'],counters['wrong_xy'])
    verify(HERE/'audit.json',report)
