"""Evaluate corrected trajectories under sparse Wi-Fi and no-radio conditions."""
import numpy as np
import json
from sparse_recovery.run import (mask,stream,inertial,source,target,file,asset,predfile,
       assets as original,YEARS as BLE,switch,fix_mask,isolated,models,dest,magnetic)
from .prepare import cache,signals,load,display,score,evaluate,verify,checksum,HERE,ROOT
from .validate import assets,corrections
from .survey import encode,events
from .sequence import select,delay


def one(job):
    d=signals(job)
    base=load(cache(job))['view']
    # Drop the former posterior and all derived display values, including the full radio floor.
    d={k:d[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
    prior=load(dest(job))['plain']
    t=d['t']
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    seen,packets=mask(load(target(job)),load(file(job)),d['start'][0],'sparse')
    x,ok=magnetic(t,acc,seen['MAGN'])
    field=asset(job[0],'field')[1],load(predfile(job))['field']
    e,_=stream(d,prior,acc,seen,packets,original(job[0]),inertial(job,d)['turn'],job[0] in BLE)
    pts,p=switch((d['pts'],e['p']),field,fix_mask(t,seen))
    a,nets=assets(job[0])
    reduced=events(packets,t,a.data['keys'])
    paths={'prior':base}
    for key,g,wifi in [('sparse',(pts,p),reduced),('none',field,np.zeros_like(reduced))]:
        q=dict(d,pts=g[0],p=g[1],prior=prior)
        z=isolated(dict(q,v=d['delta']),*g)
        if key=='sparse':
            q.update(active=e['active'],take=e['take'],z=np.where(e['take'],e['z'],z))
        else:
            q.update(active=d['delta'],take=np.zeros(len(t),bool),z=z)
        raw=models(job,q)['supported']
        paths[key]=display(q,raw)
        r,on=encode(wifi)
        obs=dict(wifi=r,radio=on,field=x[:,:3].astype('f4'),mag=ok)
        c=corrections(q,raw,obs,a,nets)
        corrected=select(q,raw,c)['slight']
        paths[key+'_new']=delay(q,display(q,corrected))
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/reduced.py','signal_path/sequence_lock.json',
         'signal_path/sequence.json','radio_budget/validation.json','sparse_recovery/run.py')}


if __name__=='__main__':
    verify(HERE/'reduced_lock.json',lock())
    result=evaluate(one,2)
    verify(HERE/'reduced.json',result)
