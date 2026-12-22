"""Confirm the stricter rule on the smoother baseline, with no batch access at decision time."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import learn,collect as c,online,align,stream_eval,policy
from .collect import p


def main():
    files=p.ready()
    signals=c.ready()
    ctrl=p.c.load('control')['files']
    meta,models=learn.ready()
    counts=Counter()
    latency=[]
    for yr in p.YEARS:
        job=next(j for j in p.pm.jobs() if j[0]==yr)
        rows=p.train(yr,files)
        keys,banks=align.build(rows,list(range(len(rows))))
        w=p.load(job,files)
        d=p.c.inputs(job,ctrl)
        s=d['full']
        v=d['v'][p.c.MODES.index('full')]
        r=c.load(job,'full',signals)
        pred=policy.assess(s,v,r,models)
        _,views,_=policy.choose(s,v,r,pred)
        tracker=online.Tracker(keys,banks,models,strict=True)
        shown,dt=stream_eval.replay(w,v,s,tracker)
        np.testing.assert_allclose(shown,views['strict'],atol=1.e-6,rtol=0)
        latency.append(dt[::2])
        counts.update(runs=1,ticks=len(dt),over500=int((dt>500.).sum()),
                      different=int((np.linalg.norm(shown-s,axis=1)>1.e-5).sum()))
        print(yr,len(s),'matched strict',flush=True)
    q=np.quantile(np.concatenate(latency),[.5,.95,.99,1.])
    result=dict(source=stream_eval.source(),strict=p.hashfile(c.HERE/'strict_stream.py'),
                weights=meta['weights'],counts=counts,
                ms={k:round(float(v),4) for k,v in zip(('p50','p95','p99','max'),q)})
    (c.HERE/'strict_stream.json').write_text(json.dumps(result,indent=2)+'\n','utf8',newline='\n')
    print(counts,result['ms'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
