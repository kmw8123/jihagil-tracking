"""Paired 2 x 2 on frozen screens, scoring measured endpoints only after prediction."""
from collections import Counter, defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import evaluate as h
from segment_motion import evaluation as streams, cache
from signal_match.baseline import path
from pressure_pair import evaluate as ev
from . import MODES, SITES, stamp, check, read, save, source
from . import train
from .features import evidence

CASES=('control','offer','refit','both')


def version():
    return source() | stamp("""evaluate.py training.json ../history_rank/metrics.json
        ../history_rank/evaluate.py ../segment_motion/cache.py ../segment_motion/input-phone.json
        ../segment_motion/evaluation.py ../segment_motion/streams.json ../pressure_pair/evaluate.py
        ../route_transfer/evaluate.py ../signal_match/baseline.py ../recorder_channels/evaluate.py""")


def paths(models, mode, a, view, prior):
    check(set(a)=={'t','s','v','z','score'} and mode in MODES,'Input channels')
    s,v,z,q=[a[k] for k in ('s','v','z','score')]
    points,x,valid=evidence(s,view,v,z,q,mode=='research',np.arange(len(v)),prior)
    config=h.CASES[h.MAIN[mode]]
    out={}
    chosen={}
    i=np.arange(len(v))
    for model,keys in zip(models,(CASES[:2],CASES[2:]),strict=True):
        scores=np.zeros(valid.shape)
        if valid.any():
            scores[valid]=model.predict(x[valid])
        for key,pred in zip(keys,(scores[:,:-1],scores),strict=True):
            j=pred.argmax(1)
            target=points[i,j]
            best=pred[i,j]
            used=(j==points.shape[1]-1)&(best>=config[0])
            check(not (used&~valid[:,-1]).any(),'Invalid suggestion')
            result,n=h.est.adjust(s,view,v,target,best,*config)
            out[key]=result
            chosen[key]=(used,n)
    return out,chosen


def truncate(a,n):
    return {k:x[:(n+1)//2 if k in ('score','z') else n] for k,x in a.items()}


def run(mode,models):
    records=[]
    stats=defaultdict(Counter)
    seen=set()
    walks=cache.walks(mode) if mode=='phone' else streams.walks(mode)
    for site,i,a,view,old,origin in walks:
        check(site in SITES and i in range(h.infer.rec.N[site]) and (site,i) not in seen,
              'Expected unchanged development split')
        seen.add((site,i))
        with np.load(path((site,'validation',i)),allow_pickle=False) as d:
            prior=d['plain']
            np.testing.assert_allclose(d['origin'],origin,atol=1.e-8,rtol=0.)
            np.testing.assert_array_equal(d['t'],a['t'])
        result,counts=paths(models,mode,a,view,prior)
        np.testing.assert_array_equal(result['control'],old)
        for key,out in result.items():
            selected,n=counts[key]
            stats[key].update(h.ev.motion(view,out))
            stats[key].update(requests=n,prior_above=int(selected.sum()))
        for n in (len(view)//2,len(view)//2+1):
            y,c=paths(models,mode,truncate(a,n),view[:n],prior[:n])
            for key in CASES:
                np.testing.assert_array_equal(result[key][:n],y[key])
                np.testing.assert_array_equal(counts[key][0][:n],c[key][0])
        records.append((site,i,a['t'],origin,False,result))
        if len(records)%10==0:
            print(mode,len(records),'walks',flush=True)
    check(len(seen)==63 and all(d['ticks']==56533 for d in stats.values()),'Coverage')
    return records,stats


def score(mode,raw):
    records,stats=raw
    rows=[ev.row(*row) for row in records]
    group=ev.group([row|dict(values={'masked' if k=='control' else k:x for k,x in row['values'].items()})
                    for row in rows])
    group['scores']['control']=group['scores'].pop('masked')
    group.update(motion=stats,cuts=2*len(records),threshold=h.CASES[h.MAIN[mode]][0])
    reference=read('../history_rank/metrics')['modes'][mode]['scores'][h.MAIN[mode]]
    check(all(group['scores']['control'][k]==v for k,v in reference.items()),'Control mismatch')
    strata=defaultdict(Counter)
    for row in rows:
        for k,x in row['values'].items():
            strata[row['site']].update({k:int(h.ev.success(x,5).sum())})
        strata[row['site']].update(marks=len(row['values']['both']),walks=1)
    group['sites']=strata
    print(mode,[(k,q['pass3'],q['pass5'],q['changes_joint']) for k,q in group['scores'].items()],
          group['paired']['both']['5'],flush=True)
    return group


def main():
    src=version()
    models=(h.train.load(),train.load())
    data={mode:run(mode,models) for mode in MODES}
    check(src==version(),'Changed inputs')
    report={mode:score(mode,data[mode]) for mode in MODES}
    save('metrics',dict(source=src,modes=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
