"""Check the forecast itself after replay. No diagnostic is provided to the tracker."""
import json
from collections import Counter
from threadpoolctl import threadpool_limits
import numpy as np
from . import early,early_eval,forecast,prepare as p


def origin(f,i,truth_floor):
    k=i-early.LEAD
    valid=k>=0
    k=k.clip(0)
    stable=valid&(k>=early.before(f)[i])
    same=f[k]==truth_floor
    return k,valid,stable,same


def assess(f,i,truth,truth_floor,r):
    k,valid,stable,same=origin(f,i,truth_floor)
    supplied=r['valid'][k]&valid[:,None]
    available=supplied.any(1)
    top=r['score'][k].argmax(1)
    peak=r['score'][k].max(1)
    gap=abs(r['z'][k]-truth[:,None])
    chosen=gap[np.arange(len(top)),top]
    out={}
    for name,mask in [('all',np.ones(len(k),bool)),('stable',stable),('changed',valid&~stable),('short',~valid)]:
        def n(t):
            return int((mask&t).sum())
        supported=available&(peak>0)&same
        out[name]=Counter(marks=int(mask.sum()),available=n(available),floor=n(same&valid),
          pool5=n(((gap<=5.)&supplied).any(1)&same),best3=n(supported&(chosen<=3.)),
          best5=n(supported&(chosen<=5.)),strong=n(available&(peak>=.7)),
          strong_near=n(supported&(chosen<=5.)&(peak>=.7)))
    return out


def main():
    meta=forecast.ready()
    files=p.c.load('control')
    totals={m:{} for m in ('full','sparse')}
    for job in p.pm.jobs():
        w=p.c.inputs(job,files['files'])
        pred={m:early_eval.stream(meta,job,m,None) for m in totals}
        with np.load(p.pm.source(job),allow_pickle=False) as raw:
            y=raw['POSI']
        i,z=p.pm.clock(w,y)
        for m,r in pred.items():
            result=assess(w[m][:,2],i,z,y[1:,3],r)
            for k,counts in result.items():
                totals[m].setdefault(k,Counter()).update(counts)
    for m,d in totals.items():
        print(m,d)
        if d['all']['marks']!=691 or d['all']!=d['stable']+d['changed']+d['short']:
            raise ValueError('Mismatched forecast times')
    result=dict(source=p.hashfile(p.HERE/'diagnose.py'),prediction=meta['source'],modes=totals)
    (p.HERE/'forecast_accuracy.json').write_text(json.dumps(result,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
