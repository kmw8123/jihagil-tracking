"""Measure a stateful replay using only the current feature packet and a fixed training bank."""
import json
import time
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import history as h
from . import learn,collect as c,policy,online,align,evaluate
from .collect import p


def source():
    return dict(replay=evaluate.version(),**{k:p.hashfile(c.HERE/(k+'.py')) for k in ('stream_eval','online')})


def replay(w,v,s,tracker):
    times=w['time']
    if (np.diff(times)<0).any():
        raise ValueError('Unsorted signals')
    left=times.searchsorted(w['t'][0]-.5,side='right')
    result=[]
    dur=[]
    for i,t in enumerate(w['t']):
        right=times.searchsorted(t,side='right')
        packets={k:w[k][left:right] for k in (*h.PACKET,'selected')}
        left=right
        start=time.perf_counter()
        result.append(tracker.push(t,v[i],s[i],w['mag'][i],w['valid'][i],packets))
        dur.append((time.perf_counter()-start)*1000.)
    return np.asarray(result),np.asarray(dur)


def main():
    files=p.ready()
    signals=c.ready()
    ctrl=p.c.load('control')['files']
    meta,models=learn.ready()
    src=source()
    counts=Counter()
    latency=[]
    modes=Counter()
    for yr in p.YEARS:
        # Deterministic sensor-independent selection, without checking marker coordinates.
        job=next(j for j in p.pm.jobs() if j[0]==yr)
        rows=p.train(yr,files)
        keys,banks=align.build(rows,list(range(len(rows))))
        w=p.load(job,files)
        d=p.c.inputs(job,ctrl)
        for mode in (('fast','sparse','none') if yr=='2022' else ('fast',)):
            v=d['v'][p.c.MODES.index(mode)]
            s=d[mode]
            r=c.load(job,mode,signals)
            pred=policy.assess(s,v,r,models)
            _,views,_=policy.choose(s,v,r,pred)
            tracker=online.Tracker(keys,banks,models,'full' if mode=='fast' else mode)
            shown,dt=replay(w,v,s,tracker)
            np.testing.assert_allclose(shown,views['value'],atol=1.e-6,rtol=0)
            if len(tracker.history)>201 or len(tracker.hits)>101:
                raise ValueError('Unbounded history')
            latency.append(dt)
            counts.update(runs=1,ticks=len(dt),second_updates=len(dt[::2]),over500=int((dt>500.).sum()),
                          different=int((abs((shown[:,0]-s[:,0])+1j*(shown[:,1]-s[:,1]))>1.e-5).sum()))
            modes[mode]+=1
            print(yr,mode,len(s),'matched',flush=True)
    sec=np.concatenate([a[::2] for a in latency])
    q=np.quantile(sec,[.5,.95,.99,1.])
    result=dict(source=src,weights=meta['weights'],counts=counts,modes=modes,
                ms={k:round(float(v),4) for k,v in zip(('p50','p95','p99','max'),q)})
    if src!=source():
        raise ValueError('Stale streaming code')
    (c.HERE/'stream.json').write_text(json.dumps(result,indent=2)+'\n','utf8',newline='\n')
    print(counts,result['ms'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
