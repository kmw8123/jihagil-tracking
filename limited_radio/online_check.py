"""Causal stream-vs-batch agreement before examining any evaluation positions."""
import numpy as np
from .model import expert,modalities,dispatch,combine
from .validate import (HERE,ROOT,verify,checksum,load,dest,mode,source,target,withhold,
                       build,asset,causal,likelihood,local,smooth,display)
from .online import Limited


def run(yr,scenario):
    job=yr,'validation',0
    d=mode(load(dest(job)),'field')
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    obs=withhold(load(target(job)),d['start'][0],scenario)
    n=min(len(d['t']),240)
    t,v=d['t'][:n],d['v'][:n]
    d.update(t=t,v=v,prior=d['prior'][:n])
    feats=build(t,acc,obs)
    raw,ok=feats['combined']
    x,ready=feats['field']
    wifi,ble,xbf=modalities(raw,x.shape[1])
    actual=build(t,acc,dict(obs,WIFI=obs['WIFI'][:0]))['combined'][0]
    np.testing.assert_allclose(xbf,actual,atol=1e-8,rtol=0.)
    bindings=dict(full=asset(yr,'combined'),field=asset(yr,'field'),special=expert(yr))
    full=likelihood(bindings['full'],(causal(raw,v,'combined'),ok))
    field=likelihood(bindings['field'],(causal(x,v,'field'),ready))
    special=bindings['special']
    if special is not None:
        special=likelihood(special,(causal(xbf,v,'combined'),ble|ready))
    policies=dispatch(full,field,special,wifi,ble)
    cases={}
    for label in ('specialist','renewed'):
        selector=policies[label]
        output=local(d,*combine(full,field,special,selector))
        check=smooth(d,display(d,output,True))
        client=Limited(t0=d['start'][0],ref=d['ref'].item(),boost=label=='renewed',**bindings)
        live=[]
        for i in range(n):
            live.append(client.step(t[i],d['prior'][i],v[i],raw[i],ok[i]))
            assert selector[i]==client.tracker.grid.choice
        np.testing.assert_allclose(live,check,atol=1.e-5,rtol=0.)
        cases[label]=dict(ticks=n,switches=int(np.count_nonzero(np.diff(selector))),
            counts=np.bincount(selector,minlength=4).tolist(),max_abs=round(float(np.nanmax(abs(live-check))),8))
    return cases


def lock():
    return {k:checksum(ROOT/k) for k in ('limited_radio/online.py','limited_radio/online_check.py',
         'limited_radio/model.py','walking_signal/stream.py','walking_signal/screen.py')}


if __name__=='__main__':
    report={}
    for yr,case in [('2018','sparse'),('2022','sparse_ble'),('2025','cycle')]:
        report[yr]=run(yr,case)
        print(yr,report[yr],flush=True)
    verify(HERE/'online.json',dict(cases=report,hashes=lock()))
