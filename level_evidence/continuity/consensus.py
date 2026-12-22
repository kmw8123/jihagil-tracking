"""Additional magnetic agreement, after evaluating direction-only guards."""
import numpy as np
from floors.model import smooth
from .guard import Decision
from .policy import inputs
from .guard_eval import (jobs,signals,load,cache,observe,score,switches,summary,checksum,
                         verify,HERE,lock as previous_lock)

POLICIES=('agree','gaining')


def predict(row):
    old,ok,best,scores,votes=inputs(row)
    i=np.arange(len(old))
    current=smooth(row['mag'],8)
    past=smooth(row['mag'],32)
    gap=current[i,best]-current[i,old]
    change=gap-(past[i,best]-past[i,old])
    result={}
    for key,mask in [('agree',gap>0.),('gaining',(gap>0.)&(change>0.))]:
        decision=Decision('direction')
        samples=zip(row['level'],ok,best,scores,votes['anchored'],
                    votes['transition']&mask,row['pending'],row['count'],strict=True)
        result[key]=np.array([decision.step(*s) for s in samples])
    return result


def one(job):
    if job not in jobs():raise ValueError('Development only')
    d=signals(job)
    prior=load(cache(job,'best'))['view']
    eligible=job[0]=='2022' and not bool(d['pressure'])
    levels=predict(observe(job,d,prior)) if eligible else {k:prior[:,2] for k in POLICIES}
    paths={'prior':prior}
    costs={}
    for k,v in levels.items():paths[k]=np.c_[prior[:,:2],v]
    for k,p in paths.items():
        edits=int(np.count_nonzero(p[:,2]!=prior[:,2]))
        costs[k]=[*switches(p[:,2]),edits,int(edits>0)]
    return score(job,d,paths),costs,len(prior),eligible


def lock():
    return {p:checksum(HERE/p) for p in ('guard_lock.json','guard.json','consensus.py','CONSENSUS.md')}


if __name__=='__main__':
    verify(HERE/'guard_lock.json',previous_lock())
    verify(HERE/'consensus_lock.json',lock())
    verify(HERE/'consensus.json',summary([one(j) for j in jobs()]))
