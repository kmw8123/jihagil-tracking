"""Run all display policies before accessing the reference marker file for each walk."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import predict as old
from sequence_match import policy
from turn_arrival.evaluate import measure
from anchor_memory import base as b
from field_turn.audit import aggregate,details
from cross_support import control
from . import display,audit,predict,train
from .train import HERE,p


def version():
    return dict(input=predict.version(),legacy=old.version(),reference=b.version(),
        external={k:p.hashfile(HERE.parent/k) for k in ('cross_support/control.py','cross_support/metrics.json',
             'sequence_match/policy.py','signal_sequence/control.py')},
        files={k:p.hashfile(HERE/k) for k in ('evaluate.py','display.py','audit.py','DECISION.md')})


def main():
    src=version()
    fixed=json.loads((HERE.parent/'cross_support/metrics.json').read_text('utf8'))
    arc=b.Archive()
    meta=predict.ready()
    legacy=old.ready()
    if fixed['weights']!=dict(landmark=legacy['weights'],alignment=arc.weights['weights']):
        raise ValueError('Control drift')
    rows,people,dry=({m:[] for m in b.MODES} for _ in range(3))
    motion,switches,tables=({m:{} for m in b.MODES} for _ in range(3))
    counts={m:Counter() for m in b.MODES}
    checks=0
    for job in p.pm.jobs():
        if job[1]!='validation':
            raise ValueError('No independent test records allowed')
        w=arc.raw(job)
        frozen={}
        for m in b.MODES:
            v=w['v'][b.MODES.index(m)]
            prior=b.evaluation.stream(legacy,job,m)
            r=predict.load(job,m,meta)
            path,base,_=policy.choose(w[m],v,b.c.load(job,m,arc.retrieval),b.ds.load(job,m,arc.weights))
            s=base['strict']
            a,d,arms=display.compare(s,v,prior,r,path)
            display.prefix(s,v,prior,r,path,a,d)
            checks+=1
            for x in a.values():
                if (not np.isfinite(x).all() or not np.array_equal(x[:,2],s[:,2])
                    or np.max(abs(np.diff(b.xy(x))))>1.50001):
                    raise ValueError('Motion constraint')
            measure(dict(screen=s,active=v),a,motion[m],switches[m])
            counts[m].update({k:int(x.sum()) for k,x in d.items() if x.dtype==bool})
            frozen[m]=(a,d,arms,v)
        with np.load(p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        with np.load(p.pm.cache(job,'full'),allow_pickle=False) as f:
            pressure=bool(f['pressure'])
        i,z=p.pm.clock(w,y)
        if np.any(y[1:,0]-w['t'][i]>.501):
            raise ValueError('Marker sampling')
        for m,(a,d,arms,v) in frozen.items():
            people[m].append(details(job,w,dict(screen=a['baseline'],active=v),y))
            row=p.c.ctl.score_walk(job,w,a)
            rows[m].append(row)
            if not pressure:
                dry[m].append(row)
            audit.tally(tables[m],arms,d,a['baseline'],v,i,z,y[1:,3],row[1])
    modes={}
    for m in b.MODES:
        scores=p.c.ctl.summary(rows[m])
        hands=[t for t in rows[m] if t[0][0] in ('2018','2019')]
        for k,r in scores.items():
            stat=motion[m][k]
            stat['ratio']=round(stat.pop('distance')/stat.pop('imu'),6)
            if r['references']!=691 or r['missing'] or r['changes']!=98 or switches[m][k]['changed_ticks']:
                raise ValueError('Incomplete')
            if k in ('legacy','baseline','legacy_now','legacy_history'):
                key={'legacy':'guard','baseline':'baseline'}.get(k,k.removeprefix('legacy_'))
                if r!=fixed['modes'][m]['scores'][key]:
                    raise ValueError('Reference disagreement')
            q=r['vs_baseline']['5m']
            print(m,k,r['pass3'],r['pass5'],q['gain'],q['loss'],stat['reverse'],flush=True)
        modes[m]=dict(scores=scores,hands=p.c.ctl.summary(hands),no_pressure=p.c.ctl.summary(dry[m]),
            movement=switches[m],motion=motion[m],requests=counts[m],point=tables[m],
            groups=aggregate(rows[m],people[m]))
    if checks!=252 or version()!=src:
        raise ValueError('Replay changed')
    train.dump(HERE/'metrics.json',dict(source=src,checks=checks,predictions=len(meta['files']),
        weights=meta['weights'],modes=modes))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
