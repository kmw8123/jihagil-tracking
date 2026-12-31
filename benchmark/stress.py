"""V2 stress suite. The geometry is shared with V1. This is a diagnostic, not a new test set."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
from lab import ROOT, config, paired, save
import numpy as np
from .grade import Grader, stats, summary
from .refit import tempo
from .simulate import sensors, simulate, donors, footsteps, complex2
from .stations import stations, load_graph, walks
from tracking.pipeline import Tracker

STYLES=('freeze','jump','bias','blackout','lag')


def case(record, k):
    # Disjoint seed family. Every model sees exactly the same observations.
    r=tempo(record,91000+k)
    style=STYLES[k%len(STYLES)]
    rep=12000+k
    t=r['t']
    raw,p,_=sensors(r,donors('test'),rep)
    fixes,_=simulate(t,complex2(r['xy']),r['id'],rep,style)
    return r,style,(t.copy(),raw,fixes,p,float(r['floor'][0]),footsteps(r,rep))


def one(task):
    site,cfg=task
    graph=load_graph(site)
    grader=Grader(site,graph)
    result=[]
    with Tracker(site,graph,{}) as base, Tracker(site,graph,cfg) as candidate:
        for k,record in enumerate(walks(site)):
            r,style,obs=case(record,k)
            ids=base.track(*obs)
            new=candidate.track(*obs)
            if new.shape!=ids.shape or new.dtype.kind not in 'iu' or np.any(new < -1) or np.any(new>=len(graph['xy'])):
                raise ValueError('Invalid predicted nodes')
            ref=grader.prepare(r)
            x,y=grader.score(ref,ids),grader.score(ref,new)
            a,b=stats(x),stats(y)
            b.update(gains=int(np.sum(x['use'] & y['hit'] & ~x['hit'])),
                     losses=int(np.sum(x['use'] & x['hit'] & ~y['hit'])))
            result.append((site,style,k,a,b))
    print(site,len(result),'walks',flush=True)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--config',default=ROOT/'configs/no-intake.toml',type=Path)
    cli.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=config(args.config)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=sum(pool.map(one,[(s,cfg) for s in stations]),[])
    if len(rows)!=289:raise ValueError('Incomplete stress suite')
    results={}
    for name in ('total',*stations,*STYLES):
        a,b=Counter(),Counter()
        for site,style,k,before,after in rows:
            if name in ('total',site,style):
                a.update(before)
                b.update(after)
        results[name]=paired(dict(before=summary(a),after=summary(b)))
    save(args.out,dict(version='stress-v2',config=cfg,results=results,rows=rows))
    print(results)


if __name__=='__main__':
    main()
