"""Reproduce intermittent reception online without validation marker labels."""
import numpy as np
from .radio import (asset,load,mode,dest,target,source,withhold,build,likelihood,causal,
            fallback,local,display,smooth,HERE,ROOT,verify,checksum,YEARS)
from .switch import streaming
from .screen import Screen


def case(yr):
    job=yr,'validation',0
    d=mode(load(dest(job)),'field')
    with np.load(source(job),allow_pickle=False) as a:acc=a['ACCE']
    obs=withhold(load(target(job)),d['start'][0],'cycle')
    t=d['t']
    full,field=asset(yr,'combined'),asset(yr,'field')
    x=build(t,acc,obs)
    raw,ok=x['combined']
    mag,use=x['field']
    first=mag.shape[1]
    has=(raw[:,first:first+(raw.shape[1]-first)//2]>0).any(1)
    mix=fallback(likelihood(full,(causal(raw,d['v'],'combined'),ok)),
                 likelihood(field,(causal(mag,d['v'],'field'),use)),has)
    ref=smooth(d,display(d,local(d,*mix),True))
    walker=streaming(t0=d['start'][0],ref=d['ref'].item(),wireless=full,field=field)
    ui=Screen(d['start'][0],d['ref'].item())
    pred=[]
    n=min(300,len(t))
    for j in range(n):
        v=d['v'][j]
        q=walker.step(t[j],d['prior'][j],v,raw[j],ok[j])
        if walker.grid.with_radio!=has[j]:raise ValueError('Mode flag')
        pred.append(ui.step(t[j],v,q['walk']))
    np.testing.assert_allclose(pred,ref[:n],atol=1.e-5,rtol=0.)
    return dict(ticks=n,radio=int(has[:n].sum()),changes=int(np.count_nonzero(np.diff(has[:n]))),
                max_m=round(float(np.nanmax(abs(pred-ref[:n]))),7))


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/switch.py','walking_signal/switch_check.py',
            'walking_signal/radio_lock.json','walking_signal/online_check.json')}


if __name__=='__main__':
    cases={yr:case(yr) for yr in YEARS}
    print(cases)
    verify(HERE/'switch_check.json',dict(cases=cases,hashes=lock()))
