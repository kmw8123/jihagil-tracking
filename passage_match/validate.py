"""Measure screen crossings in fixed development trajectories, no interpolated truth."""
import json
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from route_lattice.joint import mix,corrected,output,trial,score,replay,returns
from route_lattice.validate import package,paired
from route_vote.audit import source,clock
from .predict import (prediction,HERE,ROOT,jobs,cache,MODES,load,save,verify,checksum,KEYS,
                       lock as frozen)
from .control import goal


def original(job,mode):
    return load(trial(job,mode,'final'))['ramp_floor' if mode=='full' else 'ramp']


def view(job,d,mode,z):
    out=replay(dict(d,z=z),'selective')[0]
    return corrected(job,d,out) if mode=='full' else out


def audit(d,views,obs,y):
    i,truth=clock(d,y)
    level=y[1:,3]
    right=views['prior'][i,2]==level
    old=views['prior'][i]
    fail=right&(abs(old[:,0]+1j*old[:,1]-truth)>5.)
    result=Counter()
    for key,q in obs.items():
        w=q['w'][i]
        good=abs(q['z'][i]-truth[:,None])<=5.
        available=((w>0.)&good).any(1)
        strong=(w*good).sum(1)>.50
        top=good[np.arange(len(i)),w.argmax(1)]&w.any(1)
        for k,m in [('available',available),('majority',strong),('top',top)]:
            result[key+'_'+k]=int((right&m).sum())
            result[key+'_repair_'+k]=int((fail&m).sum())
    return result


def one(job):
    all_modes={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        base=mix(d,q)['ramp']
        paths={'prior':original(job,mode)}
        obs={k:load(prediction(job,mode,k)) for k in KEYS}
        for name,key,radius in (('near','near',6.),('dense','dense',6.),('wide','dense',12.)):
            paths[name]=view(job,d,mode,goal(d,base,obs[key],radius))
        all_modes[mode]=d,paths,obs
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {k:(score(job,d,paths),audit(d,paths,obs,y),{n:Counter(returns(p[:,2])) for n,p in paths.items()})
            for k,(d,paths,obs) in all_modes.items()}


def summary(rows):
    previous=json.loads((ROOT/'route_lattice/joint.json').read_text('utf8'))
    result={}
    for mode in MODES:
        data,diagnostics,flips=zip(*(r[mode] for r in rows))
        out=package(data)
        out['routes']=paired(data)
        out['diagnosis']=dict(sum(diagnostics,Counter()))
        out['changes']={k:dict(sum((v[k] for v in flips),Counter())) for k in flips[0]}
        for yr,r in out['scores'].items():
            old=previous[mode]['scores'][yr]['ramp_floor' if mode=='full' else 'ramp']
            for key in ('references','pass5','pass3','floor_count','changes_joint','p90_m'):
                if r['prior'][key]!=old[key]:raise ValueError('Prior mismatch')
        for k,r in out['scores']['all'].items():
            print(mode,k,*[r[h] for h in ('pass5','pass3','changes_joint','p90_m','gain','loss')],
                  out['motion'][k]['ratio'],out['motion'][k]['reverse_pct'],flush=True)
        print(mode,out['diagnosis'],flush=True)
        result[mode]=out
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/prediction.json','passage_match/prediction_lock.json',
        'passage_match/control.py','passage_match/validate.py','passage_match/SCREEN.md',
        'route_lattice/joint.json','route_lattice/joint.py','gap_control/adaptive.py')}


if __name__=='__main__':
    verify(HERE/'prediction_lock.json',frozen())
    verify(HERE/'validation_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs()))
    verify(HERE/'validation.json',summary(rows))
