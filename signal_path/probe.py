"""Verify both intermittent-radio outputs against batch estimates on early real prefixes."""
import numpy as np
from .intermittent import IntermittentWalker
from .sample import weights,POLICY
from .prepare import ROOT,HERE,signals,jobs,load,display,checksum,verify,ProcessPoolExecutor
from .reduced import (source,mask,file,target,original,asset,predfile,fix_mask,stream,
                     inertial,dest,switch,isolated,models,BLE,events,encode,corrections,select,delay)
from signal_match.features import build
from wifi_history.features import wifi_packet


def one(job):
    yr=job[0]
    original_obs=signals(job)
    full={k:original_obs[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
    data=inertial(job,full)
    # Test four preselected minutes, including the natural missing-compass trace when available.
    n=min(480,len(full['t']))
    d={k:(v[:n] if k in ('v','delta','t') else v) for k,v in full.items()}
    prior=load(dest(job))['plain'][:n]
    seen,packets=mask(load(target(job)),load(file(job)),d['start'][0],'sparse')
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    args,wk,keys=original(yr)
    a,nets=weights(yr)
    t=d['t']
    raw,ok=build(t,acc,seen)['combined']
    field,available=build(t,acc,seen)['field']
    entry=events(packets,t,keys)
    radio=events(wifi_packet(packets),t,wk) if yr in BLE else entry
    extra=events(packets,t,a.data['keys'])
    walker=IntermittentWalker(t0=d['start'][0],ref=d['ref'].item(),pressure=data['p'][0],
             atlas=a,offset_models=nets,policy=POLICY,field=asset(yr,'field'),**args)
    out=[]
    legacy=[]
    used=[]
    for i,now in enumerate(t):
        out.append(walker.step(now,prior[i],d['v'][i],raw[i],ok[i],data['X'][i],data['turn'][i],
              data['valid'][i],data['p'][i+1],available[i],radio[i],entry[i],extra[i]))
        legacy.append(walker.without_shift)
        used.append(not walker.use_field)
    present=fix_mask(t,seen)
    np.testing.assert_array_equal(used,present)
    e,_=stream(d,prior,acc,seen,packets,(args,wk,keys),data['turn'][:n],yr in BLE)
    grid=asset(yr,'field')[1],load(predfile(job))['field'][:n]
    pts,p=switch((d['pts'],e['p']),grid,present)
    z=isolated(dict(prior=prior,v=d['delta']),pts,p)
    q=dict(e,pts=pts,p=p,z=np.where(e['take'],e['z'],z))
    goal=models(job,q)['supported']
    before=display(q,goal)
    u,on=encode(extra)
    obs=dict(wifi=u,radio=on,field=field[:,:3].astype('f4'),mag=available)
    corrected=select(q,goal,corrections(q,goal,obs,a,nets))[POLICY]
    after=delay(q,display(q,corrected))
    np.testing.assert_allclose(legacy,before,atol=.001,rtol=0.,err_msg=str(job))
    np.testing.assert_allclose(out,after,atol=.001,rtol=0.,err_msg=str(job))
    return dict(ticks=n,with_wifi=int(present.sum()),switches=int(np.count_nonzero(np.diff(present))),
            error_m=round(float(np.nanmax(abs(np.asarray(out)-after))),8),
            before_m=round(float(np.nanmax(abs(np.asarray(legacy)-before))),8))


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/probe.py','signal_path/intermittent.py',
           'signal_path/reduced_lock.json','signal_path/sample_lock.json','sparse_recovery/validation.json')}


if __name__=='__main__':
    verify(HERE/'probe_lock.json',lock())
    cases=[job for job in jobs() if job[2]==0 or signals(job)['take'].any()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,cases))
    print(rows,flush=True)
    verify(HERE/'probe.json',rows)
