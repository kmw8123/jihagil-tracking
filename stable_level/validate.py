"""Recompute all dependent position and display updates where level histories change."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from signal_path.prepare import display,score,paired,package
from corridor_bank.combined import heading,models
from slot_signal.validate import isolated,observations
from slot_signal.orbit import missing
from .audit import jobs,cache,load,signals,ROOT,HERE,verify,checksum,switches,predict,lock as audit_lock


CHOSEN=('project','pressure','both')


def recalculate(job,d,levels):
    q=dict(d,prior=np.c_[d['prior'][:,:2],levels])
    base=isolated(dict(q,v=q['delta']),q['pts'],q['p'])
    mag=observations(job,d['t'])['field'][1]
    absent=missing(mag)
    if absent.any():
        z,use,v=heading(job,q,absent)
        q.update(active=np.where(use,v,q['delta']),take=use,z=np.where(use,z,base))
    else:
        q.update(active=q['delta'],take=np.zeros(len(base),bool),z=base)
    raw=models(job,q)['supported']
    return display(q,raw)


def one(job):
    if job not in jobs():raise ValueError('Development validation only')
    d=signals(job)
    view=load(cache(job))['view']
    choices=predict(job,d)
    old=choices['prior']
    np.testing.assert_array_equal(old,view[:,2])
    seen=[(old,view)]
    paths={'prior':view}
    cost={}
    for k in CHOSEN:
        lev=choices[k]
        out=next((z for a,z in seen if np.array_equal(a,lev,equal_nan=True)),None)
        if out is None:
            out=recalculate(job,d,lev)
            seen.append((lev,out))
        np.testing.assert_array_equal(out[:,2],lev)
        paths[k]=out
    for k,x in paths.items():
        ticks=int(np.count_nonzero(x[:,2]!=old))
        cost[k]=[*switches(x[:,2]),ticks,int(ticks>0)]
    return score(job,d,paths),cost


def lock():
    return {k:checksum(ROOT/k) for k in ('stable_level/audit_lock.json','stable_level/audit.json',
           'stable_level/validate.py','corridor_bank/combined.py','corridor_bank/predict.py',
           'corridor_bank/model.py','corridor_bank/model.npz','corridor_bank/controller.py',
           'heading_rescue/gap.py','signal_path/prepare.py')}


def summarize(rows):
    data=[r[0] for r in rows]
    stats=package(data)
    stats['routes']=paired(data)
    stats['cost']={}
    baseline=json.loads((ROOT/'corridor_bank/controller.json').read_text('utf8'))['scores']
    for site,s in stats['scores'].items():
        for key in ('references','pass5','pass3','changes_joint','p90_m','floor_count','wrong_xy_only'):
            if s['prior'][key]!=baseline[site]['adaptive'][key]:raise ValueError('Wrong prior')
    plan=json.loads((HERE/'audit.json').read_text('utf8'))
    for k,s in stats['scores']['all'].items():
        costs=np.sum([row[1][k] for row in rows],axis=0)
        c=dict(zip(('switches','returns_10s','edits','records'),map(int,costs),strict=True))
        stats['cost'][k]=c
        if c!=plan[k]['cost'] or s['floor_count']!=plan[k]['all']['floor_count']:
            raise ValueError('Out of sync')
        print(k,s['pass5'],s['pass3'],s['changes_joint'],s['gain'],s['loss'],c,flush=True)
    return stats


def main():
    verify(HERE/'audit_lock.json',audit_lock())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs()),1):
            rows.append(r)
            if i%15==0:print(i,flush=True)
    verify(HERE/'validation.json',summarize(rows))


if __name__=='__main__':main()
