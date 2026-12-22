"""Replay strictly from aligned input arrays, then read development markers for scoring."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import predict
from sequence_match import policy
from turn_arrival.evaluate import measure
from anchor_memory import base as b
from . import control,audit

HERE=Path(__file__).resolve().parent


def source():
    return {k:b.p.hashfile(HERE/k) for k in ('PLAN.md','control.py','audit.py','evaluate.py')}|{
        k:b.p.hashfile(HERE.parent/k) for k in ('anchor_memory/base.py','signal_sequence/control.py',
        'sequence_match/policy.py','signal_sequence/early.py','sequence_match/metrics.json')}


def prefix(s,v,r,a,views,d):
    n=len(v)//2
    def cut(y):
        return {k:y[k][:n] for k in ('z','score','valid')}
    first,diag=control.choose(s[:n],v[:n],cut(r),cut(a))
    b.evaluation.prefix(views,d,first,diag,n)


def main():
    signature=source()
    arc=b.Archive()
    markers=predict.ready()
    weights=dict(landmark=markers['weights'],alignment=arc.weights['weights'])
    old=json.loads((b.c.HERE/'metrics.json').read_text('utf8'))['modes']
    rows={m:[] for m in b.MODES}
    motion,switches=[{m:{} for m in b.MODES} for _ in range(2)]
    errors,groups,requests=[{m:Counter() for m in b.MODES} for _ in range(3)]
    checks=0
    peak=0.
    for job in b.p.pm.jobs():
        if job[1]!='validation':
            raise ValueError('Development only')
        w=arc.raw(job)
        frozen={}
        for m in b.MODES:
            v=w['v'][b.MODES.index(m)]
            r=b.evaluation.stream(markers,job,m)
            a,prior,_=policy.choose(w[m],v,b.c.load(job,m,arc.retrieval),b.ds.load(job,m,arc.weights))
            s=prior['strict']
            views,d=control.choose(s,v,r,a)
            prefix(s,v,r,a,views,d)
            for x in views.values():
                if not np.isfinite(x).all() or not np.array_equal(x[:,2],s[:,2]):
                    raise ValueError('Invalid location or changed floor')
                peak=max(peak,float(abs(np.diff(b.xy(x))).max()))
            if peak>1.50001:
                raise ValueError('Display speed')
            measure(dict(screen=s,active=v),views,motion[m],switches[m])
            requests[m].update({name:int(d[name].sum()) for name in ('now','history','trust')})
            checks+=1
            frozen[m]=views,d,v
        with np.load(b.p.pm.source(job),allow_pickle=False) as raw:
            y=raw['POSI']
        i,z=b.p.pm.clock(w,y)
        if np.any(y[1:,0]-w['t'][i]>.501):
            raise ValueError('Stale marker')
        for m,(views,d,v) in frozen.items():
            rec=b.p.c.ctl.score_walk(job,w,views)
            rows[m].append(rec)
            args=views['baseline'],v,i,z,y[1:,3]
            audit.count(errors[m],rec[1],d,*args)
            audit.cohort(w['fast'],*args,rec[1],d,groups[m])
    report={}
    for m in b.MODES:
        scores=b.p.c.ctl.summary(rows[m])
        if any(scores['baseline'][k]!=v for k,v in old[m]['scores']['strict'].items() if k!='vs_baseline'):
            raise ValueError('Different strict display')
        for k,r in scores.items():
            stat=motion[m][k]
            stat['ratio']=round(stat.pop('distance')/stat.pop('imu'),6)
            if (r['references']!=691 or r['missing'] or r['changes']!=98 or
                    switches[m][k]['changed_ticks'] or r['floor_count']!=scores['baseline']['floor_count']):
                raise ValueError('Incomplete scoring')
            delta=r['vs_baseline']['5m']
            print(m,k,r['pass3'],r['pass5'],delta['gain'],delta['loss'],r['changes_joint'],flush=True)
        report[m]=dict(scores=scores,errors=errors[m],original_neither=groups[m],
                       requests=requests[m],motion=motion[m],switches=switches[m])
    if checks!=252 or source()!=signature or any(groups[m]['original']!=21 for m in b.MODES):
        raise ValueError('Partial or changed replay')
    if predict.ready()['weights']!=weights['landmark'] or b.ds.output()['weights']!=weights['alignment']:
        raise ValueError('Model changed')
    result=dict(source=signature,weights=weights,prefix_checks=checks,peak=round(peak,8),modes=report)
    (HERE/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
