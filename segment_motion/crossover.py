"""Hold both downstream procedures fixed across two verified positioning histories."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import evaluation as ev,prepare as p,stamp,check,read,save,cache
h=ev.h
e=p.c.e


def version():
    return p.version()|stamp('CROSSOVER.md crossover.py comparison.json cache.py evaluation.py '
            'input-policy.json ../route_transfer/online.py ../route_transfer/online_check.py '
            '../history_rank/fit.json ../history_rank/estimator.py ../pressure_pair/evaluate.py')


def post(model,a):
    v=a['v']
    raw=a['s']
    base,_=h.combined.online_check.replay('research',raw,v,a)
    goal=h.est.rank(model,raw,base,v,a['z'],a['score'],True)
    ranked,_=h.est.adjust(raw,base,v,*goal,*h.CASES['strict'])
    np.testing.assert_array_equal(raw[:,2],ranked[:,2])
    return base,ranked


def forecast():
    model=h.train.load()
    records=[]
    counts=Counter()
    index=p.ready()
    for (s,i,l,policy,_,origin),(s1,i1,r,grid,ranked,origin1) in zip(
            cache.walks('policy'),ev.walks('research'),strict=True):
        check((s,i)==(s1,i1),'Different walk or order')
        np.testing.assert_array_equal(origin,origin1)
        np.testing.assert_array_equal(l['t'],r['t'])
        lv,lx=post(model,l)
        rv,rx=post(model,r)
        np.testing.assert_allclose(rv[:,:2],grid[:,:2],rtol=0,atol=1.e-7)
        src=p.load(s,i,index)
        if i==0:
            for a,one,two in ((l,lv,lx),(r,rv,rx)):
                cut=len(l['t'])//2
                short={k:w[:(cut+1)//2 if k in ('score','z') else cut] for k,w in a.items()}
                b,c=post(model,short)
                np.testing.assert_allclose(b,one[:cut],rtol=0.,atol=1.e-7)
                np.testing.assert_allclose(c,two[:cut],rtol=0.,atol=1.e-7)
                counts.update(cuts=1)
        views=dict(late=l['s'],late_grid=lv,late_ranked=lx,early=r['s'],early_grid=rv,
                   early_ranked=rx,masked=policy,original=ranked)
        for x in views.values():
            ev.ev.motion(x,x)
        records.append((s,i,l['t'],origin,bool(src['pressure']),views))
        counts.update(walks=1,ticks=len(l['t']),floor_diff=int(np.sum(l['s'][:,2]!=r['s'][:,2])))
        if i==0:
            print('replaying',s,flush=True)
    check(p.ready()==index and counts['walks']==63 and counts['ticks']==56533 and counts['cuts']==10,
          'Different inputs')
    return records,counts


def main():
    src=version()
    records,counts=forecast()
    samples=[e.row(*row) for row in records]
    results={}
    for k,part in (('all',samples),('present',[d for d in samples if d['pressure']]),
                   ('absent',[d for d in samples if not d['pressure']])):
        report=e.group(part)
        for a,b in (('late','early'),('late_grid','early_grid'),('late_ranked','early_ranked'),
                    ('early_ranked','original')):
            pair=e.group([d|dict(values={'masked':d['values'][a],b:d['values'][b]}) for d in part])
            report['paired'][a+'-to-'+b]=pair['paired'][b]
        results[k]=report
        print(k,[(tag,d['pass3'],d['pass5'],d['floor_count'],d['changes_joint'])
                 for tag,d in report['scores'].items()],flush=True)
    ref=read('comparison')['groups']['all']['positions']
    a=results['all']['scores']
    for orig,key in (('prior','late'),('early','early'),('policy','masked'),('ranked','original')):
        check(a[key]==ref[orig],'Unmatched display')
    check(src==version(),'Freshness')
    save('crossover',dict(source=src,counts=counts,results=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
