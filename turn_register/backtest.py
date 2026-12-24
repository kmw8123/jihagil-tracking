"""Matched portability check of the motion-only incremental lead."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from temporal_vote import replay as current
from corridor_posterior import evaluate as ev,inputs
from route_evidence.motion import follow
from . import pace,stamp,check,save,read,cache,digest,LOCAL

MODES=('research','none','sparse','full')


def version():
    return stamp('CHECK.md backtest.py pace.py pace-scores.json ../temporal_vote/replay.py '
       '../temporal_vote/freeze.json ../temporal_vote/scores.json ../corridor_posterior/inputs.py '
       '../corridor_posterior/evaluate.py ../route_evidence/motion.py ../tracking/evaluate.py')


def apply(b,v):
    invalid=~np.isfinite(v)
    last=np.maximum.accumulate(np.where(invalid,np.arange(len(v)),-100))
    offset=pace.offsets(b,np.where(invalid,0j,v))['inertial']
    step=np.where(np.arange(len(v))-last>=6,offset*np.minimum(1.,2.4/abs(offset).clip(.01)),0j)
    q=b.copy()
    q[:,0]+=step.real
    q[:,1]+=step.imag
    return follow(b,q,'heading')


def inputs_for(mode):
    for (s,i,d,p),(a,j,w) in zip(current.frozen(mode),inputs.rows(mode,inputs.ready()),strict=True):
        check((s,i)==(a,j),'Unpaired inputs')
        np.testing.assert_array_equal(w['t'],d['t'])
        b=p['cautious']
        v=w['v']
        r=apply(b,v)
        n=len(v)//2
        np.testing.assert_allclose(apply(b[:n],v[:n]),r[:n],atol=1e-7,rtol=0.,equal_nan=True)
        cache.study.validate_display(b,r)
        yield (s,i,dict(t=d['t'],origin=d['origin'],base=b),
               dict(previous=b,inertial=r)),int((~np.isfinite(v)).sum())


def main():
    src=version()
    blocks={}
    records={}
    for mode in MODES:
        total=Counter()
        rows=[]
        for item,gaps in inputs_for(mode):
            rows.append(item)
            total.update(walks=1,cuts=1,ticks=len(item[2]['t']),absent=gaps)
        blocks[mode]=rows
        records[mode]=total
        print(mode,dict(total),flush=True)
    check(src==version() and all(len(v)==63 for v in blocks.values()),'All displays before labels')
    report={}
    for k,rows in blocks.items():
        r=ev.compare(rows)
        ev.report(k,r)
        reference=read('../temporal_vote/scores')['scores'][k]['groups']
        for group,values in r['groups'].items():
            check(all(reference[group]['cautious'][field]==v for field,v in values['previous'].items()
                      if field not in ('gained','lost')),'Previous display drift')
        report[k]=r
    check(src==version(),'Backtest inputs')
    save('backtest',dict(source=src,coverage=records,results=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
