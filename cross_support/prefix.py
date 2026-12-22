"""Truncate aligned inputs at every marker and compare all earlier outputs."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .evaluate import HERE,b,predict,source,control,policy


def main():
    report=json.loads((HERE/'metrics.json').read_text('utf8'))
    arc=b.Archive()
    markers=predict.ready()
    if (report['source']!=source() or report['weights']!=dict(
            landmark=markers['weights'],alignment=arc.weights['weights'])):
        raise ValueError('Different source or model')
    cuts={m:0 for m in b.MODES}
    simulated=0
    for job in b.p.pm.jobs():
        if job[1]!='validation':
            raise ValueError('Development only')
        w=arc.raw(job)
        for m in b.MODES:
            v=w['v'][b.MODES.index(m)]
            r=b.evaluation.stream(markers,job,m)
            a,prior,_=policy.choose(w[m],v,b.c.load(job,m,arc.retrieval),b.ds.load(job,m,arc.weights))
            s=prior['strict']
            views,d=control.choose(s,v,r,a)
            with np.load(b.p.pm.source(job),allow_pickle=False) as raw:
                end=w['t'].searchsorted(raw['POSI'][1:,0],side='right')
            for n in end:
                if not 0<n<=len(v):
                    raise ValueError('Bad prefix')
                def trim(x):
                    return {key:x[key][:n] for key in ('z','score','valid')}
                first,diagnostic=control.choose(s[:n],v[:n],trim(r),trim(a))
                for left,right in [(views,first),(d,diagnostic)]:
                    if any(not np.array_equal(left[k][:n],right[k]) for k in left):
                        raise ValueError('Changed prefix')
                cuts[m]+=1
                simulated+=int(n)
    if set(cuts.values())!={691} or report['source']!=source():
        raise ValueError('Incomplete replay')
    obj=dict(checks=cuts,ticks=simulated,metrics=b.p.hashfile(HERE/'metrics.json'),
             source=b.p.hashfile(HERE/'prefix.py'))
    (HERE/'prefix.json').write_text(json.dumps(obj,indent=2)+'\n','utf8',newline='\n')
    print('Marker prefixes',sum(cuts.values()),'ticks',simulated)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
