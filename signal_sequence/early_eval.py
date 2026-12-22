"""Score matched screens, separating repeated decisions from distinct reception times."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluate as e,forecast,fusion,prepare as p,predict


def version():
    return dict(base=e.version(),ahead=forecast.version(),
                **{k:p.hashfile(p.HERE/(k+'.py')) for k in ('fusion','early_eval')})


def stream(meta,job,m,r):
    if m=='none':
        return dict(z=np.zeros_like(r['z']),remaining=np.zeros_like(r['z']),
            score=np.zeros_like(r['score']),valid=np.zeros_like(r['valid']),
            radio=np.zeros_like(r['radio']),events=np.zeros((len(r['radio']),2),bool))
    mode='full' if m=='fast' else m
    return p.c.verified(forecast.path(job,mode),meta['files'])


def arrivals(b,lead,d):
    def n(mask):
        return int(mask.sum())
    event=lead['events']
    b.update(ticks=len(event),wifi=n(event[:,0]),ble=n(event[:,1]),any=n(event.any(1)),
             active=n(lead['radio']))
    for name in ('present','alone','trust'):
        mask=d[name]
        b.update({name:n(mask),name+'_no_update_1s':n(mask&~d['has_new']),
                  name+'_lt_two_5s':n(mask&~d['known']),name+'_at_least_two_5s':n(mask&d['known'])})


def main():
    src=version()
    meta=predict.ready()
    new=forecast.ready()
    counts={m:Counter() for m in p.c.MODES}
    def run(job,m,s,v):
        r=e.stream(meta,job,m)
        lead=stream(new,job,m,r)
        ref,views,d=fusion.solve(s,v,r,lead)
        arrivals(counts[m],lead,d)
        n=len(s)//2
        _,a,b=fusion.solve(s[:n],v[:n],{k:x[:n] for k,x in r.items()},{k:x[:n] for k,x in lead.items()})
        e.prefix(views,d,a,b,n)
        return ref,views,d
    result=e.replay(run,src)
    result.update(training=forecast.trained(),predictions={k:v for k,v in new.items() if k!='files'},events=counts)
    if result['checks']!=252 or version()!=src:
        raise ValueError('Incomplete lead check')
    for m in p.c.MODES:
        print(m,counts[m])
    (p.HERE/'ahead.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
