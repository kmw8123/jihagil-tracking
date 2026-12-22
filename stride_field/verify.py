"""Check the one-update interface on development prefixes, without any POSI labels."""
import json
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from .records import manifest,OUT,pm,HERE,hashfile,read,load,get
from .replay import prediction,trained,align,display
from .stream import Live
from .predict import survey


def check():
    sig=manifest()
    p=json.loads((OUT/'predictions.json').read_text('utf8'))
    fit,models=trained()
    if fit['model']!=p['model']:
        raise ValueError('Changed model')
    timer=[]
    error=[]
    active=0
    walks=0
    cache=read('timing')
    for job in pm.jobs():
        bank=survey(job[0],fit['sites'][job[0]]['sha256'])
        d=get(job,sig)
        matches=prediction(job,p)
        w=load(job,'sparse',cache)
        target=display(w,align(matches,'route'))
        tracker=Live(bank,models)
        n=min(len(target),80)
        actual=[]
        for i in range(n):
            start=perf_counter()
            a=tracker.step(matches['v'][i],matches['level'][i],d['mag'][i],d['valid'][i],
                w['screen'][i],w['active'][i],w['level'][i],w['take'][i],w['goal'][i])
            timer.append((perf_counter()-start)*1.e3)
            actual.append(a)
        actual=np.asarray(actual)
        walks+=1
        error.extend(np.linalg.norm(actual-target[:n],axis=1))
        active+=int((np.linalg.norm(target[:n]-w['screen'][:n],axis=1)>1.e-5).sum())
        if walks%15==0:
            print(walks,len(error),max(error),active,flush=True)
    stats=dict(arm='route',frames=len(timer),walks=walks,changed=active,
               p50_p95_ms=np.percentile(timer,[50,95]).round(3).tolist(),
               worst_m=float(max(error)),differences_above_tolerance=int((np.array(error)>1.e-5).sum()),
               source={k:hashfile(HERE/(k+'.py')) for k in ('stream','merge','verify','signature','predict')},
               model=fit['model'])
    print(stats,flush=True)
    (OUT/'check.json').write_text(json.dumps(stats,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
