"""Score causal location decisions against measurements only after producing the screens."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import evaluate as e
from . import learn,policy,collect as c
from .collect import p


def version():
    return dict(model=learn.version(),base=e.version(),
        **{k:p.hashfile(c.HERE/(k+'.py')) for k in ('policy','evaluate')})


def main():
    src=version()
    manifest=c.ready()
    train,models=learn.ready()
    files={}
    counts={k:Counter() for k in p.c.MODES}
    def run(job,m,s,v):
        r=c.load(job,m,manifest)
        values=policy.assess(s,v,r,models)
        result,views,d=policy.choose(s,v,r,values)
        n=len(v)//2
        early={k:y[:(n+1)//2] for k,y in r.items()}
        a=policy.assess(s[:n],v[:n],early,models)
        part,b,t=policy.choose(s[:n],v[:n],early,a)
        e.prefix(views,d,b,t,n)
        e.prefix(result,{},part,{},n)
        for screen in views.values():
            if np.max(abs(np.diff(screen[:,0]+1j*screen[:,1])))>1.50001:
                raise ValueError('Speed bound')
        counts[m].update(ticks=len(v),bins=len(r['ticks']),arrivals=int(r['fresh'].sum()),
            candidates=int((r['score']>0).sum()),quality=int(d['accept'].sum()),trust=int(d['trust'].sum()),
            strict=int(d['strict'].sum()))
        loc=c.OUT/f'output-{job[0]}-{job[2]}-{m}.npz'
        np.savez(loc,**values)
        files[loc.name]=p.hashfile(loc)
        return result,views,d
    log=e.replay(run,src)
    log.update(training=train,counts=counts,alignment_checks=manifest['checks'])
    if log['checks']!=252 or src!=version() or len(files)!=252:
        raise ValueError('Invalid output')
    (c.OUT/'output.json').write_text(json.dumps(dict(files=files,source=src,weights=train['weights'])),'utf8')
    (c.HERE/'metrics.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
