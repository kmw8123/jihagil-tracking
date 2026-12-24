"""Freeze all estimates first, then open development reference marks. No held-out access."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import evaluate as ev
from path_align import cache
from future_risk import trees
from . import check,replay,gate,fit,read,stamp,save,SITES

MODES=('none','research')
ARMS=('prior','map','learned','guarded')


def version():
    return fit.version()|stamp('evaluate.py validation.json weights.json fit.json '
        '../path_align/cache.py ../path_align/dev-none.json ../path_align/dev-research.json '
        '../magnetic_fix/availability.json ../tracking/evaluate.py ../route_transfer/evaluate.py')


def recommend(r,bank,cut):
    p=gate.votes(r,lambda x: trees.predict(bank,x))
    f=r['levels'][r['mass'].argmax(1)]
    return dict(prior=r['base'],map=np.repeat(f,2)[:len(r['base'])],
                learned=gate.infer(r,p,cut),guarded=gate.infer(r,p,.9))


def graph_xy(r,v,begin):
    # Horizontal ablation is shared by all pressure-blind floor arms.
    z=r['z'][np.arange(len(r['mass'])),r['mass'].argmax(1)]
    x=np.repeat(z,2)[:len(v)]
    x[1::2]+=v[1::2]
    x[0]=begin
    check(np.isfinite(x).all(),'Missing horizontal estimate')
    return np.c_[x.real,x.imag]


def prepare():
    d=read('weights')
    check(d['source']==fit.version() and d['cut']==read('fit')['cut'],'Wrong fit')
    results={}
    natural=Counter()
    for s,i,w,r in replay.walks('validation'):
        check('mark' not in w and 'z' not in w,'Supervision in inference')
        n=len(w['t'])
        f=recommend(r,d['model'],d['cut'])
        j=n//2
        h={k:a[:j if k=='base' else (j+1)//2] if k!='levels' else a for k,a in r.items()}
        early=recommend(h,d['model'],d['cut'])
        horizontal=graph_xy(r,w['v'],w['begin'])
        np.testing.assert_array_equal(horizontal[:j],graph_xy(h,w['v'][:j],w['begin']))
        for arm in f:
            np.testing.assert_array_equal(f[arm][:j],early[arm])
        results[s,i]=(w,f,{'masked_all':{k:np.c_[horizontal,f[k]] for k in ARMS}})
    for mode in MODES:
        for s,i,data in cache.walks(mode):
            w,f,views=results[s,i]
            base=data['base']
            check('truth' not in data and 'marks' not in data and np.isfinite(base).all(),'Invalid input')
            np.testing.assert_allclose(w['t'],data['t'],rtol=0.,atol=1.e-8)
            np.testing.assert_allclose(w['origin'],data['origin'],rtol=0.,atol=1.e-8)
            if not bool(w['pressure']) and mode=='none':
                np.testing.assert_allclose(w['v'],data['v'],rtol=0.,atol=1.e-7)
                natural.update(walks=1,ticks=len(w['v']))
            views[mode]={}
            for arm in ARMS:
                path=base.copy()
                if not bool(w['pressure']) and arm!='prior':
                    # Respect stronger existing evidence at instants with no intervention.
                    use=f[arm]!=f['prior']
                    path[use,2]=f[arm][use]
                np.testing.assert_array_equal(path[:,:2],base[:,:2])
                views[mode][arm]=path
    check(len(results)==63 and natural['walks']==12,'Missing walks')
    return results,natural


def summarize(records,mode):
    stats={}
    activity={k:Counter() for k in ARMS}
    for (s,i),(w,f,views) in records.items():
        t=w['t']
        y=ev.truth(s,i)
        natural=not w['pressure']
        change=np.diff(y[:,3])!=0
        allrows=np.ones(len(change),bool)
        groups={'all':allrows,'change':change,'stable':~change,s:allrows,
            'multi' if change.any() else 'single':allrows,
            'absent' if natural else 'suppressed' if mode=='masked_all' else 'present':allrows}
        if natural:
            groups.update(absent_change=change,absent_stable=~change)
        paths=views[mode]
        for arm,path in paths.items():
            activity[arm].update(ticks=len(t),walks=1,
                other=int((path[:,2]!=paths['prior'][:,2]).sum()),**gate.events(path[:,2]))
            d,correct,transition=ev.evaluate(t,path,y,w['origin']).T
            np.testing.assert_array_equal(transition,change)
            a=correct==1
            b=a&(d<=5.)
            if arm=='prior':
                prev=a
                hit=b
                dist=d
            np.testing.assert_array_equal(dist,d)
            for key,m in groups.items():
                c=stats.setdefault(key,{}).setdefault(arm,Counter())
                c.update(points=int(m.sum()),walks=int(m.any()),floor=int((m&a).sum()),
                  pass5=int((m&b).sum()),pass3=int((m&a&(d<=3.)).sum()),
                  gained=int((m&b&~hit).sum()),lost=int((m&~b&hit).sum()),
                  fixed=int((m&a&~prev).sum()),broken=int((m&~a&prev).sum()),
                  xy_only=int((m&a&~b).sum()),floor_only=int((m&~a&(d<=5.)).sum()),
                  both=int((m&~a&(d>5.)).sum()))
    return dict(groups=stats,displays=activity)


def main():
    src=version()
    records,control=prepare()
    result={}
    for mode in ('masked_all',)+MODES:
        doc=summarize(records,mode)
        for group in ('all','absent','change','absent_change'):
            print(mode,group,[(k,v['floor'],v['pass5'],v['pass3']) for k,v in doc['groups'][group].items()])
        print('display',mode,[(a,v['switches'],v['back10']) for a,v in doc['displays'].items()],flush=True)
        result[mode]=doc
    check(src==version(),'Source changed')
    save('results',dict(source=src,cut=read('weights')['cut'],velocity=control,conditions=result))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
