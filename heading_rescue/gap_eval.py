"""Separate the source of relative motion from the choice of fallback through gaps."""
import json
import numpy as np
from slot_signal.orbit_eval import observations
from slot_signal.orbit import missing
from .validate import (jobs,file,load,step,inputs,inertial,ablated,relative,tracks,score,
                       isolated,summarize,HERE,ROOT,checksum,verify,target,lock as prior_lock)
from .gap import versions


def switch(q,base,variants,absent):
    out={}
    for name,(z,ok,v) in variants.items():
        active=ok&absent
        d=dict(q,v=np.where(active,v,q['v']))
        out.update(tracks(d,{name:np.where(active,z,base)}))
    return out


def rotate(q):
    path=q['prior']
    xy=path[:,0]+1j*path[:,1]
    valid=np.isfinite(path).all(1)
    level=path[:,2]
    reset=~valid|np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    start=np.maximum.accumulate(np.where(reset,np.arange(len(path)),0))
    anchor=xy[start]
    return anchor+1j*(xy-anchor)


def one(job):
    if job not in jobs():raise ValueError('Development only')
    d,q=step(job)
    o=inertial(job,d)
    gyro=relative(o['turn'],abs(q['v']))
    pts,a=ablated(job,d,relative(o['turn'],abs(d['v'])))
    candidates=versions(q['prior'],gyro,pts,a)
    old=load(file(job,'shift'))['turn']
    normal={'prior':old}
    absent=missing(observations(job,d['t'])['field'][1])
    counts=np.zeros(4,int)
    if absent.any():
        grid,p,b,missing_steps=inputs(job,d)
        np.testing.assert_array_equal(missing_steps,absent)
        base=isolated(q,grid,p)
        original=versions(q['prior'],q['v'],grid,b)
        normal.update(switch(q,base,candidates,absent))
        normal.update(switch(q,base,{'hold_original':original['hold']},absent))
        counts=[int(absent.sum())]+[int((k[1]&absent).sum()) for k in candidates.values()]
    else:
        normal.update({k:old for k in (*candidates,'hold_original')})
    rotated=dict(q,v=q['v']*1j)
    challenge=switch(rotated,rotate(q),candidates,np.ones(len(gyro),bool))
    challenge['prior']=challenge.pop('immediate')
    with np.load(target(job),allow_pickle=False) as aux:no_field=len(aux['MAGN'])==0
    return score(job,d,normal),score(job,d,challenge),no_field,counts


def lock():
    return {k:checksum(ROOT/k) for k in ('heading_rescue/lock.json','heading_rescue/validation.json',
            'heading_rescue/GAP.md','heading_rescue/gap.py','heading_rescue/gap_eval.py')}


def main():
    verify(HERE/'lock.json',prior_lock())
    verify(HERE/'gap_lock.json',lock())
    rows=[]
    for i,job in enumerate(jobs(),1):
        rows.append(one(job))
        if i%10==0:print(i,flush=True)
    report=summarize(rows)
    report['active_ticks']=dict(zip(('missing','immediate','hold','coast'),
                      map(int,np.sum([r[3] for r in rows],axis=0)),strict=True))
    report['perturbed_prior']=report.pop('heading_removed')
    verify(HERE/'gap.json',report)
    for k in ('normal','perturbed_prior'):
        for name,row in report[k]['scores']['all'].items():
            print(k,name,row['pass5'],row['pass3'],row['p90_m'],
                  report[k]['without_field']['scores'][name]['pass5'])
    print(report['active_ticks'])


if __name__=='__main__':main()
