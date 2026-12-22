"""Compare from preprocessed causal sensor features through final display."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from signal_path.probe import (original,asset,weights,POLICY,BLE,events,wifi_packet,build,
    signals,mask,file,target,source,inertial)
from .prepare import HERE,ROOT,jobs,cache,load,verify,checksum
from .online import frames
from .live import SparseWalker


def one(pair):
    job,mode=pair
    yr=job[0]
    d=load(cache(job,mode))
    n=min(480,len(d['t']))
    imu=inertial(job,d)
    seen,packets=mask(load(target(job)),load(file(job)),d['start'][0],mode)
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    args,wk,keys=original(yr)
    a,nets=weights(yr)
    t=d['t'][:n]
    observations=build(t,acc,seen)
    raw,ok=observations['combined']
    available=observations['field'][1]
    entry=events(packets,t,keys)
    radio=events(wifi_packet(packets),t,wk) if yr in BLE else entry
    extra=events(packets,t,a.data['keys'])
    walker=SparseWalker(t0=d['start'][0],ref=d['ref'].item(),pressure=imu['p'][0],
             atlas=a,offset_models=nets,policy=POLICY,field=asset(yr,'field'),**args)
    out=[];legacy=[];used=[];waited=[]
    for i,now in enumerate(t):
        out.append(walker.step(now,d['prior'][i],d['v'][i],raw[i],ok[i],imu['X'][i],imu['turn'][i],
              imu['valid'][i],imu['p'][i+1],available[i],radio[i],entry[i],extra[i]))
        legacy.append(walker.previous)
        used.append(not walker.use_field)
        waited.append(walker.overlay.nav.rejected)
    expected=load(frames(job,mode))
    np.testing.assert_array_equal(used,d['radio'][:n])
    np.testing.assert_array_equal(waited,expected['selective_wait'][:n])
    np.testing.assert_allclose(legacy,d['view'][:n],atol=.001,rtol=0.)
    np.testing.assert_allclose(out,expected['selective'][:n],atol=.001,rtol=0.)
    return dict(ticks=n,with_wifi=int(sum(used)),deferred=int(sum(waited)),
            error_m=round(float(np.nanmax(abs(np.asarray(out)-expected['selective'][:n]))),8))


def lock():
    return {k:checksum(ROOT/k) for k in ('gap_control/sample.py','gap_control/live.py',
         'gap_control/online_lock.json','signal_path/probe.py','signal_path/intermittent.py',
         'signal_path/live.py','signal_path/probe.json')}


if __name__=='__main__':
    verify(HERE/'sample_lock.json',lock())
    cases=[j for j in jobs() if j[2]==0 or signals(j)['take'].any()]
    modes=('sparse','none')
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(one,[(j,m) for j in cases for m in modes]))
    report={}
    for i,mode in enumerate(modes):
        rows=results[i::2]
        report[mode]=dict(walks=len(rows),ticks=sum(k['ticks'] for k in rows),
            error_m=max(k['error_m'] for k in rows),deferred=sum(k['deferred'] for k in rows),
            with_wifi=sum(k['with_wifi'] for k in rows))
    print(report)
    verify(HERE/'sample.json',report)
