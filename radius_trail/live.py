"""One-frame-at-a-time verification of the incremental ranker. Requires no reference files."""
import sys,time
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import combined as c
from . import cache,train,display,source,check,save,SITES,MODES


def provenance(mode):
    return cache.signature(mode)|train.version(mode)|source(
        'live.py display.py fit-'+mode+'.json cache-'+mode+'.json ../route_transfer/online.py')


def replay(a,models):
    views,ranks,_=display.rerank(a,models)
    tracker=display.Tracker(models)
    n=len(a['t'])
    times=np.empty(n)
    err=0.
    for j,t in enumerate(a['t']):
        start=time.perf_counter_ns()
        z,k=tracker.tick(t,a['base'][j],a['v'][j],a['z'][j],a['q'][j])
        times[j]=(time.perf_counter_ns()-start)/1.e6
        expected=complex(*views['learned'][j,:2])
        err=max(err,abs(z-expected))
        check(k==ranks['learned'][j] and abs(z-expected)<1.e-7,'Stream mismatch at tick '+str(j))
    return times,err


def main(mode):
    check(mode in MODES,'Bad mode')
    src=provenance(mode)
    files=cache.ready(mode)
    models=train.load(mode)
    timing=[]
    worst=0.
    for site in SITES:
        for i in range(c.infer.rec.N[site]):
            a=cache.load(site,i,mode,files)
            samples,error=replay(a,models)
            timing.append(samples)
            worst=max(worst,error)
        print(mode,site,len(timing),sum(map(len,timing)),worst,flush=True)
    t=np.concatenate(timing)
    check(len(timing)==63 and len(t)==56533 and files==cache.ready(mode)
          and src==provenance(mode),'Changed stream')
    values={str(q):round(float(np.percentile(t,q)),4) for q in (50,95,99,100)}
    save('live-'+mode,dict(source=src,checks=len(timing),ticks=len(t),mode=mode,
                             max_error_m=worst,rank_mismatches=0,ranker_ms=values))
    print(mode,values,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
