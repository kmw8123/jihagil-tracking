"""Exploratory development replay with fixed XY and greater switching resistance."""
import numpy as np
from .validate import summary,jobs,load,cache,signals,observe,score,switches,HERE,ROOT,verify,checksum
from .validate import lock as validation_lock
from .guard import POLICIES,predict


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
    parts=('validation_lock.json','validation.json','guard.py','guard_eval.py','GUARD.md')
    return {p:checksum(HERE/p) for p in parts}


def main():
    verify(HERE/'validation_lock.json',validation_lock())
    verify(HERE/'guard_lock.json',lock())
    rows=[one(j) for j in jobs()]
    verify(HERE/'guard.json',summary(rows))


if __name__=='__main__':main()
