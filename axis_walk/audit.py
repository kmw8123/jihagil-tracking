"""Check online parity and random-seed stability, with no oracle selection."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
import cv2
import numpy as np
from field16 import assessment
from map_motion import surface, motion
from . import live, decision, preference, prepare, compute, terrain, bearing, evaluate
from . import HERE, MODES, stamps, read
from .prepare import sv

SEEDS=(4511,3811,8051)


def worker(args):
    i,m=args
    cv2.setNumThreads(1)
    a,b=prepare.load(i)
    geo=surface.surface(a)
    coef=preference.load(i)
    stride=motion.coefficients(i)
    hd,q=bearing.load(i)
    view=decision.selected()
    plan=terrain.load(i)
    prior=b[m]
    clock=a[m+'_age']
    z,p,_=compute.load('regression',i,m,'angle')
    zero=np.zeros(12)
    results=dict(prior=prior)
    times=[]
    for seed in SEEDS if m in decision.PRIMARY else SEEDS[:1]:
        state=live.Tracker(geo,a['launch'].item(),plan,stride,view,coef,seed)
        out=[]
        estimates=[]
        for j,age in enumerate(clock):
            obs=(a['wifi'][j],a['support'][j]) if age==0 else (zero,zero)
            start=perf_counter_ns()
            point,pos,w=state.tick(prior[j],age,a['heading'][j],a['velocity'][j],a['turn'][j],
                hd[j],q[j],a['rise'][j],b['pressure'][j+1],a['gps'][j],b['z'][j],b['w'][j],*obs)
            if seed==SEEDS[0]:
                times.append((perf_counter_ns()-start)*1.e-6)
                estimates.append((pos,w))
            out.append(point)
        if seed==SEEDS[0]:
            points,weights=map(np.array,zip(*estimates,strict=True))
            np.testing.assert_allclose(points,z,atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(weights,p,atol=1.e-8,rtol=0.)
        results[str(seed)]=np.array(out)
    return results,clock,np.array(times)


def main():
    src=stamps('live.py audit.py regression.json choice.json')
    if read('regression')['source']!=evaluate.source('regression'):
        raise ValueError('Changed model')
    ids=compute.ids('regression')
    jobs=[(i,m) for m in MODES for i in ids]
    all_runs={}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for job,run in zip(jobs,ex.map(worker,jobs),strict=True):
            all_runs[job]=run
            if job[0]==ids[-1]:
                print(job[1],flush=True)
    labels=assessment.labels('regression')
    scores={}
    view=decision.selected()
    for m in MODES:
        ref=read('regression')['methods']['angle']['modes'][m]
        report=assessment.table([(y,*all_runs[i,m][:2]) for i,y in labels.items()])
        if any(report[k][str(SEEDS[0])]!=ref[k][view] for k in ('scores','screens')):
            raise ValueError('Changed display')
        times=np.concatenate([all_runs[i,m][2] for i in ids])
        scores[m]=dict(table=report,ticks=len(times),
             median_ms=round(float(np.median(times)),4),p95_ms=round(float(np.percentile(times,95)),4))
        print(m,[s['pass5'] for s in report['scores'].values()],scores[m]['p95_ms'])
    if src!=stamps(' '.join(src)):
        raise ValueError('Changed source')
    sv.train.dump(HERE/'audit.json',dict(source=src,modes=scores,selected=view,seeds=list(SEEDS)))


if __name__=='__main__':
    main()
