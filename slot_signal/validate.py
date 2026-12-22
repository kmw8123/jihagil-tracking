"""Replay all 63 development sessions from measured features before reading reference times."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from route_vote.follow import (record,inertial,apply_guard,load_config,observations,models,
                likelihood,causal,jobs,isolated,tracks,score)
from walking_signal.view import package,paired
from .extract import HERE,ROOT,YEARS,verify,checksum,file,load,save
from .features import context,events
from .train import fitted,mix,VARIANTS,catalogue,lock as train_lock


@lru_cache(None)
def assets(yr):
    info=json.loads((HERE/'training.json').read_text('utf8'))[yr]['models']
    a=models(yr)['align']
    weights={'prior':a}
    if not info:return weights,np.empty(0,int)
    for k in VARIANTS:
        path=fitted(yr,k)
        if checksum(path)!=info[k]['sha256']:raise ValueError('Model mismatch')
        weights[k]=(load(path),a[1])
    return weights,load(catalogue(yr))['keys']


def combine(p,q,usable,fraction):
    if p.shape!=q.shape or len(p)!=len(usable):raise ValueError('Mismatched signals')
    return np.where(usable[:,None],(1.-fraction)*p+fraction*q,p)


def probabilities(job,d):
    weights,keys=assets(job[0])
    x,ok=observations(job,d['t'])['combined']
    xx=causal(x,d['v'],'combined')
    pts,p=likelihood(weights['prior'],(xx,ok))
    r,ready=context(events(load(file(job)),d['t'],keys))
    m={k:likelihood(weights[k],(mix(xx,r,k),ready))[1] if k in weights else np.zeros_like(p) for k in VARIANTS}
    return pts,p,r,ready,m


def alternatives(p,m,ready):
    result={'prior':p}
    for k,model in m.items():
        result[k]=combine(p,model,ready,1.)
        result['half_'+k]=combine(p,model,ready,.5)
    result['all']=combine(p,.5*(m['mobile']+m['full']),ready,2./3.)
    return result


def step(job):
    if job[1]!='validation':raise ValueError(job)
    d,_,_=record(job)
    a=apply_guard(inertial(job,d),d['v'],*load_config())
    return d,dict(d,v=a)


def one(job):
    d,q=step(job)
    pts,p,r,ready,m=probabilities(job,d)
    raw={k:isolated(q,pts,z) for k,z in alternatives(p,m,ready).items()}
    paths=tracks(q,raw)
    # Keep only development outputs in the external cache, no address mappings.
    save(file(job,'prediction'),**paths,ready=ready)
    return score(job,d,paths),int(ready.sum()),len(ready)


def summarize(rows):
    r=package(rows)
    r['routes']=paired(rows)
    old=json.loads((ROOT/'route_vote/follow.json').read_text('utf8'))
    for yr,z in r['scores'].items():
        for k in ('pass5','pass3','floor_count','wrong_both','wrong_xy_only','changes_joint','median_m','p90_m'):
            assert z['prior'][k]==old['scores'][yr]['step_align'][k]
    for k,v in r['scores']['all'].items():
        print(k,v['pass5'],v['pass3'],v['p90_m'],r['motion'][k]['ratio'],r['motion'][k]['reverse_pct'],
               v['gain'],v['loss'],v['changes_joint'],flush=True)
    return r


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/validate.py','slot_signal/packets.json',
        'slot_signal/training.json','slot_signal/training_lock.json','route_vote/follow.py',
        'route_vote/follow.json','causal_audit/isolated.py','walking_signal/screen.py')}


if __name__=='__main__':
    verify(HERE/'training_lock.json',train_lock())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for i,row in enumerate(pool.map(one,jobs())):
            rows.append(row)
            if i%15==0:print(i+1,flush=True)
    report=summarize([a for a,_,_ in rows])
    report['support']={}
    for yr in ('all',*YEARS):
        pairs=[(n,b) for (site,_,_),(_,n,b) in zip(jobs(),rows,strict=True) if yr in ('all',site)]
        report['support'][yr]=dict(active=sum(x[0] for x in pairs),ticks=sum(x[1] for x in pairs))
    verify(HERE/'validation.json',report)
