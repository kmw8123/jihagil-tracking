"""Controlled heading removal and normal development replay, no training or test writes."""
from pathlib import Path
import json
import numpy as np
from slot_signal.orbit_eval import (step,jobs,inputs,orbit_model,features,assets,context,events,
        file,load,causal,likelihood,isolated,tracks,score,package,paired,ROOT,checksum,verify)
from slot_signal.orbit import centers,turn
from slot_signal.validate import inertial
from signal_match.extract import target
from paired.score import tables
from .model import register,relative


HERE=Path(__file__).resolve().parent


def ablated(job,d,gyro):
    """No absolute direction or magnetic feature reaches this radio classifier."""
    _,keys=assets(job[0])
    entry=events(load(file(job)),d['t'],keys)
    r,ok=context(entry)
    displacement=causal(np.empty((len(gyro),0)),gyro,'combined')
    return likelihood(orbit_model(job[0]),(features(displacement,r),ok))


def held(q,model):
    """In an artificial all-session outage neither policy sees a fallback XY prior."""
    z,ok,v=model
    i=np.maximum.accumulate(np.where(ok,np.arange(1,len(z)+1),0))
    target=np.r_[q['ref'].item(),z][i]
    return tracks(dict(q,v=np.where(ok,v,0j)),{'live':target})['live']


def forced(q,pts,p,gyro):
    # Centers uses floor membership and availability only, not the prior XY.
    path=q['prior'].copy()
    path[np.isfinite(path).all(1),:2]=0.
    free,ok,start=centers(path,np.zeros_like(gyro),pts,p)
    delta=turn(gyro,free,ok,start)
    target,use,_=centers(path,delta,pts,p)
    old=(target,use,delta)
    new=register(gyro,free,ok,start)
    orig=(free,ok,np.zeros_like(gyro))
    return {k:held(q,v) for k,v in [('prior',old),('registered',new),('radio_only',orig)]}


def live(job,d,q,gyro):
    path=load(file(job,'shift'))['turn']
    pts,p,b,missing=inputs(job,d)
    if not missing.any():
        return dict(prior=path,registered=path,relative_original=path),[0,0,0,0]
    base=isolated(q,pts,p)
    free,ok,start=centers(q['prior'],np.zeros_like(gyro),pts,b)
    v=turn(q['v'],free,ok,start)
    z,used,_=centers(q['prior'],v,pts,b)
    cases={'prior':(z,used,v),'registered':register(gyro,free,ok,start),
           'relative_original':register(q['v'],free,ok,start)}
    out={}
    counts=[int(missing.sum())]
    for key,(estimate,ready,delta) in cases.items():
        take=missing&ready
        counts.append(int(take.sum()))
        adj=dict(q,v=np.where(take,delta,q['v']))
        out.update(tracks(adj,{key:np.where(take,estimate,base)}))
    np.testing.assert_allclose(path,out['prior'],atol=1.e-6,rtol=0.)
    return out,counts


def one(job):
    if job not in jobs():raise ValueError('Development validation only')
    d,q=step(job)
    o=inertial(job,d)
    gyro=relative(o['turn'],abs(q['v']))
    normal,ticks=live(job,d,q,gyro)
    pts,p=ablated(job,d,relative(o['turn'],abs(d['v'])))
    challenge=forced(q,pts,p,gyro)
    with np.load(target(job),allow_pickle=False) as aux:
        absent=len(aux['MAGN'])==0
    return score(job,d,normal),score(job,d,challenge),absent,ticks


def summarize(rows):
    report={}
    for i,k in enumerate(('normal','heading_removed')):
        data=[r[i] for r in rows]
        a=package(data)
        a['routes']=paired(data)
        for absent,name in ((True,'without_field'),(False,'with_field')):
            subset=[r[i][0][2] for r in rows if r[2]==absent]
            a[name]=dict(traces=len(subset),scores={model:tables(np.vstack([s[model] for s in subset]))
                         for model in subset[0]})
        report[k]=a
    ref=json.loads((ROOT/'slot_signal/orbit.json').read_text('utf8'))
    for yr,stats in report['normal']['scores'].items():
        for key in ('pass5','pass3','floor_count','p90_m','median_m','wrong_xy_only','missing','changes_joint'):
            if stats['prior'][key]!=ref['scores'][yr]['turn'][key]:
                raise ValueError('Mismatch in turn comparison')
    report['active_ticks']=dict(zip(('missing','prior','registered','relative_original'),
                      map(int,np.sum([r[3] for r in rows],axis=0)),strict=True))
    return report


def lock():
    return {k:checksum(ROOT/k) for k in ('heading_rescue/PLAN.md','heading_rescue/model.py',
        'heading_rescue/validate.py','slot_signal/orbit_train.json','slot_signal/orbit_eval.py',
        'slot_signal/orbit.py','slot_signal/validate.py','slot_signal/orbit_fit.py','slot_signal/orbit.json',
        'slot_signal/features.py','walking_signal/screen.py','walking_signal/validate.py')}


def main():
    verify(HERE/'lock.json',lock())
    rows=[]
    for i,job in enumerate(jobs(),1):
        rows.append(one(job))
        if i%10==0:print(i,flush=True)
    report=summarize(rows)
    verify(HERE/'validation.json',report)
    for k in ('normal','heading_removed'):
        for name,row in report[k]['scores']['all'].items():
            print(k,name,row['pass5'],row['pass3'],row['p90_m'],
                  report[k]['without_field']['scores'][name]['pass5'])
    print(report['active_ticks'])


if __name__=='__main__':main()
