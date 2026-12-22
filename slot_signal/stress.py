"""Apply the same simulated scan constraints before inference for both competing policies."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from walking_signal.radio import (withhold,source,target,build,mode,dest,cache,
                              asset,predfile,fallback,grade,collect)
from .validate import (jobs,load,assets,likelihood,causal,events,context,file,mix,combine,tracks,
             inertial,apply_guard,load_config,isolated,HERE,ROOT,checksum,verify)

CASES=('full','unknown','half_map','wifi','ble','sparse','sparse_ble','cycle','none')


def restrict(a,observed,case):
    if case not in CASES:raise ValueError('Unknown scenario')
    if case=='full':return a
    wifi=(a['kind']==0)&np.isin(a['time'],observed['WIFI'][:,0])
    ble=(a['kind']==1)&np.isin(a['time'],observed['BLE4'][:,0])
    keep=wifi|ble
    if case=='unknown':keep[:]=False
    if case=='half_map':keep&=a['source']%2==0
    return {k:v[keep] for k,v in a.items()}


def one(job):
    yr,part,i=job
    if part!='validation':raise ValueError(job)
    # Both GPS conditions exclude the historical 2022 floor correction based on full Wi-Fi.
    gps=mode(load(dest(job)),'field')
    no=mode(load(cache(*job,kind='modes')),'field')
    np.testing.assert_array_equal(gps['prior'][:,2],no['prior'][:,2])
    np.testing.assert_array_equal(gps['v'],no['v'])
    delta=apply_guard(inertial(job,gps),gps['v'],*load_config())
    w,keys=assets(yr)
    aux=load(target(job))
    data=load(file(job))
    field=asset(yr,'field')[1],load(predfile(job))['field']
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    t=gps['t']
    counts={}
    paths={'gps':{},'off':{}}
    memo={}
    for case in CASES:
        pattern=case if len(aux['BLE4']) else {'wifi':'full','ble':'none','sparse_ble':'sparse'}.get(case,case)
        if pattern in memo:
            orig=memo[pattern]
            for s in paths:paths[s][case]=paths[s][orig]
            counts[case]=counts[orig]
            continue
        memo[pattern]=case
        cfg='full' if case in ('unknown','half_map') else case
        ob=withhold(aux,gps['start'][0],cfg)
        cols=build(t,acc,ob)
        a,ok=cols['combined']
        z=a[:,cols['field'][0].shape[1]:]
        has=(z[:,:z.shape[1]//2]>0.).any(1)
        x=causal(a,gps['v'],'combined')
        pts,p=likelihood(w['prior'],(x,ok))
        r,ready=context(events(restrict(data,ob,case),t,keys))
        ready=ready&has
        if case in ('none','unknown') and ready.any():raise ValueError('Should have no matching radio')
        counts[case]=[len(t),int(has.sum()),int(ready.sum())]
        b=likelihood(w['full'],(mix(x,r,'full'),ready))[1] if 'full' in w else np.zeros_like(p)
        plus=combine(p,b,ready,.5)
        if not ready.any():np.testing.assert_array_equal(plus,p)
        for name,d in [('gps',gps),('off',no)]:
            q=dict(d,v=delta)
            z0=isolated(q,*fallback((pts,p),field,has))
            z1=isolated(q,*fallback((pts,plus),field,has)) if ready.any() else z0
            paths[name][case]=tracks(q,dict(prior=z0,half_full=z1))
    return counts,{name:{k:grade(job,gps,values) for k,values in cases.items()} for name,cases in paths.items()}


def lock():
    return {k:checksum(ROOT/k) for k in ('slot_signal/stress.py','slot_signal/STRESS.md',
             'slot_signal/validation_lock.json','walking_signal/radio.py','walking_signal/radio.json')}


if __name__=='__main__':
    verify(HERE/'stress_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for j,r in enumerate(pool.map(one,jobs())):
            rows.append(r)
            if j%15==0:print(j+1,flush=True)
    counts={case:np.sum([r[0][case] for r in rows],axis=0).tolist() for case in CASES}
    scores={}
    for source_key in ('gps','off'):
        scores[source_key]={}
        for case in CASES:
            s=collect([r[1][source_key][case] for r in rows])
            scores[source_key][case]={yr:z['all'] for yr,z in s.items()}
            m=s['all']['all']
            if case in ('none','unknown'):assert m['prior']==m['half_full']
            print(source_key,case,counts[case][-1],*[r['pass5'] for r in m.values()],flush=True)
    verify(HERE/'stress.json',dict(counts=counts,scores=scores))
