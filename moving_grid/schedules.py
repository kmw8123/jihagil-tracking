"""Hold IMU, prior, site model and floor fixed. Suppress packets by arrival time only."""
from collections import Counter,defaultdict
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from radius_trail.peaks import Atlas
from . import receiver as r,field,evaluate as e,recover,source,read,save,check,SITES

g=e.g
ev=e.ev


def version():
    return r.version()|e.version('phone')|source('schedules.py receiver.json recover.py ../radius_trail/peaks.py')


def predict(case,w,grid,a,atlas,keys):
    sensor=r.select(w,keys,case)
    p,fresh=g.observations(sensor,a,atlas.net,'research',keys)
    z,q=atlas.decode(p,a['base'][:,2])
    trace=field.replay(grid,p,a['base'],a['v'],fresh)
    data=a|trace
    prior=a['base']
    raw=prior.copy()
    raw[:,:2]=np.column_stack((trace['z'].real,trace['z'].imag))
    support=e.d.screen(data,e.d.deterministic(trace['x']))
    recovery=recover.apply(data,z[:,0],q[:,0])
    out=dict(prior=prior,support=support,recovery=recovery,raw=raw)
    return out,fresh


def one(case,w,grid,a,atlas,keys):
    out,f=predict(case,w,grid,a,atlas,keys)
    n=len(f)//2
    prefix=g.c.infer.truncate(w,n)
    near={k:v[:n] for k,v in a.items()}
    left,seen=predict(case,prefix,grid,near,atlas,keys)
    np.testing.assert_array_equal(f[:n],seen)
    for key,x in out.items():
        np.testing.assert_allclose(x[:n],left[key],rtol=0.,atol=2.e-4)
    return out,f


def main(case):
    check(case in r.MODES,'Unrecognized frequency')
    src=version()
    prepared=g.p.ready()
    files=e.cache.ready('phone')
    records=defaultdict(list)
    masks=defaultdict(list)
    stats=defaultdict(Counter)
    groups={}
    routes=[]
    samples=Counter()
    for site in SITES:
        net=r.load(site)
        atlas=Atlas(net)
        grid,keys=g.survey(g.p.train(site,prepared),net,'research')
        for i in range(g.c.infer.rec.N[site]):
            frozen=e.cache.load(site,i,'phone',files)
            a={k:frozen[k] for k in ('t','v','base')}
            w=g.p.load((site,'validation',i),prepared)
            check(not {'z','mark','POSI'}&set(w),'Unexpected labels')
            inputs=g.inputs(w,'research')
            observed=r.select(inputs,keys,case)
            events=np.unique(observed['time'])
            if case=='sparse':
                check((np.diff(events)>=30.).all() and (observed['kind']==0).all(),'Schedule violation')
            out,fresh=one(case,inputs,grid,a,atlas,keys)
            samples.update(walks=1,ticks=len(fresh),ticks_with_reception=int(fresh.sum()),
                           wifi=int((observed['kind']==0).sum()),ble=int((observed['kind']==1).sum()),
                           times=len(events))
            for k in ('prior','support','recovery'):
                stats[k].update(ev.motion(a['base'],out[k]))
            y=ev.truth(site,i)
            for k,v in out.items():
                records[k].append(ev.evaluate(a['t'],v,y,frozen['origin']))
            change=np.diff(y[:,3])!=0
            for k,flag in [('single',not change.any()),('multi',change.any()),
                           ('hand_protocol',site in ('2018','2019')),*[(s,s==site) for s in SITES]]:
                masks[k].append(np.full(len(change),flag))
            masks['change'].append(change)
            masks['negative'].append(y[1:,3]<0)
            order=ev.points(y)
            routes.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(change))
        print(case,site,samples['walks'],samples['ticks_with_reception'],flush=True)
    scores=e.compare(records,masks,routes)
    check(scores['prior']==read('results-phone')['values']['prior'],'Changed baseline')
    check((len(routes),len(groups),samples['walks'],samples['ticks'])==(691,25,63,56533) and
          src==version() and prepared==g.p.ready() and files==e.cache.ready('phone'),'Coverage')
    for k,v in scores.items():
        print(case,k,v['scores']['pass3'],v['scores']['pass5'],v['paired']['5'],flush=True)
    save('schedule-'+case,dict(source=src,schedule=case,values=scores,stats=stats,samples=samples,routes=len(groups)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
