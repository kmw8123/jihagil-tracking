"""Evaluate follow-up trajectories from identical frozen networks and clocks."""
import sys
from collections import Counter,defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from . import schedules as s,follow,read,source,save,check,SITES

g,ev=s.g,s.ev


def version(case):
    return s.version()|source('FOLLOW.md lag.py follow.py schedule-'+case+'.json')


def one(case,w,grid,a,atlas,keys):
    sensor=s.r.select(w,keys,case)
    p,fresh=g.observations(sensor,a,atlas.net,'research',keys)
    peaks,confidence=atlas.decode(p,a['base'][:,2])
    data=a|s.field.replay(grid,p,a['base'],a['v'],fresh)
    raw=a['base'].copy()
    raw[:,:2]=np.c_[data['z'].real,data['z'].imag]
    views=dict(prior=a['base'],raw=raw,recovery=s.recover.apply(data,peaks[:,0],confidence[:,0]))
    half=len(p)//2
    for key,flag in [('limit',True),('track',False)]:
        views[key]=follow.apply(data,flag)
        prefix=follow.apply({k:v[:half] for k,v in data.items()},flag)
        np.testing.assert_allclose(views[key][:half],prefix,rtol=0.,atol=1.e-8)
    return views


def main(case):
    check(case in ('off','full'),'Unknown comparison')
    src=version(case)
    ref=read('schedule-'+case)
    check(ref['source']==s.version(),'Stale experiment')
    files=s.e.cache.ready('phone')
    prepared=g.p.ready()
    records=defaultdict(list)
    masks=defaultdict(list)
    stats=defaultdict(Counter)
    groups={}
    routes=[]
    walks=0
    for site in SITES:
        net=s.r.load(site)
        atlas=s.Atlas(net)
        grid,keys=g.survey(g.p.train(site,prepared),net,'research')
        for i in range(g.c.infer.rec.N[site]):
            frozen=s.e.cache.load(site,i,'phone',files)
            a={k:frozen[k] for k in ('t','v','base')}
            w=g.p.load((site,'validation',i),prepared)
            check(not {'z','mark','POSI'}&set(w),'Labels in predictions')
            out=one(case,g.inputs(w,'research'),grid,a,atlas,keys)
            for k in ('prior','recovery','limit','track'):
                stats[k].update(ev.motion(a['base'],out[k]))
            y=ev.truth(site,i)
            for k,v in out.items():
                records[k].append(ev.evaluate(a['t'],v,y,frozen['origin']))
            change=np.diff(y[:,3])!=0
            for k,flag in [('single',not change.any()),('multi',change.any()),
                           ('hand_protocol',site in ('2018','2019')),*[(q,q==site) for q in SITES]]:
                masks[k].append(np.full(len(change),flag))
            masks['change'].append(change)
            masks['negative'].append(y[1:,3]<0)
            order=ev.points(y)
            routes.extend([groups.setdefault((site,min(order,order[::-1])),len(groups))]*len(change))
            walks+=1
        print(case,site,walks,flush=True)
    values=s.e.compare(records,masks,routes)
    check(all(values[k]==ref['values'][k] for k in ('prior','recovery','raw'))
          and stats['recovery']==ref['stats']['recovery'],'Reproduction failure')
    paired={}
    for left,right in [('raw','limit'),('limit','recovery'),('recovery','track')]:
        paired[left+'-'+right]=ev.paired(np.vstack(records[left]),np.vstack(records[right]),np.array(routes))
    check((len(routes),len(groups),walks)==(691,25,63) and src==version(case)
          and prepared==g.p.ready() and files==s.e.cache.ready('phone'),'Coverage')
    for k,r in values.items():
        print(case,k,r['scores']['pass3'],r['scores']['pass5'],stats.get(k),flush=True)
    print({k:v['5'] for k,v in paired.items()})
    save('lag-'+case,dict(source=src,schedule=case,values=values,stats=stats,paired=paired,
                          walks=walks,routes=len(groups)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
