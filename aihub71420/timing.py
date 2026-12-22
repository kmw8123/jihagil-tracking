"""Reconstruct the two-station baseline before any display experiments.

Only cached sensor-driven outputs are saved. Read reference markers after replay.
"""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .station_transfer import (ROOT, pm, observe, current_ticks, load_map, attributes, mean_score,
                               station_models, estimate, apply, score_walk, summary, read, hashfile)

DIRECTORY=ROOT/'timing'


def file(job,mode):
    if job[1]!='validation' or mode not in pm.MODES:
        raise ValueError('Development only')
    return DIRECTORY/f'{job[0]}-{job[2]}-{mode}.npz'


def measurements(ev,t,stations,keys,atlas):
    ticks,sel=current_ticks(t,ev.t)
    raw=np.full((len(t),4),np.nan)
    if len(ticks):
        for sub,cos,loc,x in attributes(atlas,ev.signal(keys).take(sel)):
            raw[ticks[sub]]=estimate(cos,loc,mean_score(stations,x.reshape(-1,x.shape[-1])))
    return raw,len(ticks)


def generate(job,mode,stations):
    d=pm.load(pm.cache(job,mode))
    previous=pm.load(pm.final_file(job,mode))
    ev=observe(job,mode,d['start'][0])
    fixes,n=measurements(ev,d['t'],stations,*load_map(job[0]))
    if mode=='none' and n or mode=='sparse' and (np.diff(ev.t)<29.99999).any():
        raise ValueError('Radio masking')
    goal=apply(d['prior'],d['active'],previous['target'],d['take'],fixes)
    if n:
        q=pm.load(pm.output(job,mode))
        screen=pm.display(d,q,goal,policy='momentum')
        if mode=='full':
            screen=pm.corrected(job,d,screen)
    else:
        np.testing.assert_array_equal(goal,previous['target'])
        screen=previous['screen']
    path=file(job,mode)
    np.savez(path,screen=screen,goal=goal,fix=fixes,active=d['active'],take=d['take'],
             level=d['prior'][:,2],heard=d['radio'],prior=d['prior'][:,0]+1j*d['prior'][:,1])
    scores=score_walk(job,d,dict(baseline=previous['screen'],stations_only=screen))
    return scores,Counter(walks=1,scans=n,ticks=len(goal)),hashfile(path)


def load(job,mode,manifest):
    path=file(job,mode)
    if hashfile(path)!=manifest[mode][path.name]:
        raise ValueError('Prediction cache changed')
    return pm.load(path)


def main():
    DIRECTORY.mkdir(exist_ok=True)
    old=read('station-transfer')
    models,hashes=station_models()
    if old['score_models']!=hashes:
        raise ValueError('Model drift')
    sig={}
    for mode in pm.MODES:
        rows=[]
        counts=Counter()
        sig[mode]={}
        for job in pm.jobs():
            row,count,digest=generate(job,mode,models)
            sig[mode][file(job,mode).name]=digest
            counts.update(count)
            rows.append(row)
            if len(rows)%20==0:
                print(mode,len(rows),flush=True)
        ref=old['modes'][mode]
        scores=summary(rows)['stations_only']
        if scores!=ref['scores']['stations_only'] or counts!=ref['exposure']:
            raise ValueError('Reconstruction mismatch')
        print(mode,scores['pass5'],scores['floor_count'],flush=True)
        (ROOT/'timing.json').write_text(json.dumps(sig,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
