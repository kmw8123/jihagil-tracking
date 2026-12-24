"""Post hoc development check. Only modify walks without an initial barometer sample."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from path_align import cache
from future_risk import trees
from signal_match.score import seq,undirected
from route_transfer import evaluate as ev
from . import combine,repeat,joint,gate,stamp,read,save,check,replay,MODES

ARMS=('previous','location','height')
SAMPLES=10000


def version():
    return combine.version()|stamp('conditional.py AFTER.md combined.json support.json '+
         ' '.join('../path_align/dev-'+mode+'.json' for mode in MODES))


def correct(data,start_pressure,obs):
    base=data['base']
    if start_pressure:
        return dict.fromkeys(ARMS,base)
    path=combine.bounded(base,joint.apply(base,obs,.8,False))
    vertical=base.copy()
    vertical[:,2]=path[:,2]
    return dict(previous=base,location=path,height=vertical)


def prepare():
    model=read('repeat')
    check(model['source']==repeat.version()|stamp('train.json'),'Bad model')
    sensors={}
    for s,i,w,r in replay.walks('validation'):
        check(not {'z','mark'}&set(w),'Development truth')
        obs=None
        if not bool(w['pressure']):
            x,z,f=joint.measure(w,r)
            obs=joint.expand(w,z,f,trees.predict(model['model'],x))
        sensors[s,i]=(w['t'],w['origin'],bool(w['pressure']),obs)
    streams={mode:{} for mode in MODES}
    totals={}
    for mode in MODES:
        counts=Counter()
        for s,i,d in cache.walks(mode):
            t,origin,pres,obs=sensors[s,i]
            np.testing.assert_allclose(t,d['t'],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(origin,d['origin'],atol=1.e-8,rtol=0.)
            n=len(t)//2
            result=correct(d,pres,obs)
            early=correct({'base':d['base'][:n]},pres,None if pres else tuple(x[:n] for x in obs))
            for k in ARMS:
                np.testing.assert_array_equal(result[k][:n],early[k])
                if pres:
                    np.testing.assert_array_equal(result[k],d['base'])
                check(np.isfinite(result[k]).all(),'Missing output')
            streams[mode][s,i]=(t,origin,pres,result)
            counts.update(walks=1,ticks=len(t),cuts=1,active=int(not pres))
        totals[mode]=counts
        check(counts['walks']==63 and counts['ticks']==56533 and counts['active']==12,'Schedule')
    return streams,totals


def interval(table):
    counts=np.array(list(table.values()),dtype=int)
    ix=np.random.default_rng(714340).integers(len(counts),size=(SAMPLES,len(counts)))
    d=counts[ix].sum(1)
    p=100.*d[:,1]/d[:,0]
    return dict(routes=len(counts),better=int((counts[:,1]>0).sum()),worse=int((counts[:,1]<0).sum()),
                recovered=int(counts[:,1].sum()),lo=round(float(np.quantile(p,.025)),3),
                hi=round(float(np.quantile(p,.975)),3))


def evaluate(stream):
    metrics={};activity={};routes={k:{} for k in ARMS}
    for (s,i),(t,origin,pres,out) in stream.items():
        y=ev.truth(s,i)
        change=np.diff(y[:,3])!=0
        key=s,undirected(seq(y))
        masks={'all':np.ones(len(change),bool),'change':change,'stable':~change,
                'multi' if change.any() else 'single':np.ones(len(change),bool),
                'present' if pres else 'absent':np.ones(len(change),bool)}
        if not pres:
            masks.update(absent_change=change,absent_stable=~change)
        for k in ARMS:
            path=out[k]
            delta=np.linalg.norm(path[:,:2]-out['previous'][:,:2],axis=1)
            speed=np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)
            activity.setdefault(k,Counter()).update(ticks=len(path),over3mps=int((speed>1.50001).sum()),
                    moved=int((delta>.01).sum()),other=int((path[:,2]!=out['previous'][:,2]).sum()),
                    **gate.events(path[:,2]))
            errors=ev.evaluate(t,path,y,origin)
            floor=errors[:,1]==1
            success=floor&(errors[:,0]<=5.)
            near=floor&(errors[:,0]<=3.)
            if k=='previous':
                p=success
                f=floor
            routes[k].setdefault(key,np.zeros(2,int))[:]+=[len(change),int(success.sum())-int(p.sum())]
            for group,m in masks.items():
                metrics.setdefault(group,{}).setdefault(k,Counter()).update(points=int(m.sum()),
                    pass3=int((m&near).sum()),pass5=int((m&success).sum()),floor=int((m&floor).sum()),
                    gained=int((m&success&~p).sum()),lost=int((m&~success&p).sum()),
                    fixed=int((m&floor&~f).sum()),broken=int((m&~floor&f).sum()))
    return dict(groups=metrics,displays=activity,paired={k:interval(d) for k,d in routes.items()})


def main():
    src=version()
    streams,totals=prepare()
    reports={mode:evaluate(x) for mode,x in streams.items()}
    for mode,d in reports.items():
        print(mode,[(k,m['pass5'],m['pass3'],m['floor'],m['gained'],m['lost'],d['displays'][k]['back10'])
             for k,m in d['groups']['all'].items()],d['paired']['location'],flush=True)
    check(src==version(),'Source changed')
    save('conditional',dict(source=src,cut=.8,samples=SAMPLES,totals=totals,scores=reports))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
