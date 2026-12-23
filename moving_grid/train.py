"""Select the risk of a correction on training buildings only."""
from collections import Counter
import sys
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from . import generate as g,decision as d,source,save,read,check,digest,LOCAL,SITES,MODES


def version(mode):
    return g.version(mode,'train')|source('train.py decision.py CHOICE.md train-'+mode+'.json')


def weights(mode):
    check(mode in MODES,'Unknown mode')
    return LOCAL/('correction-float-'+mode+'.joblib')


def model(mode):
    meta=read('fit-'+mode)
    f=weights(mode)
    check(version(mode)==meta['source'] and digest(f)==meta['weights'],'Changed forest')
    return joblib.load(f),meta['cut']


def utility(dist):
    return .65*(dist<=5.)+.20*(dist<=3.)+.15*np.exp(-dist/8.)


def example(a,w):
    idx=a['t'].searchsorted(w['mark'][1:,0],side='right')-1
    check(len(idx)>0 and idx.min()>=0 and max(w['mark'][1:,0]-a['t'][idx])<=.501,'Bad alignment')
    x=d.features(a)
    z=w['z'][1:]
    orig=a['base'][idx]
    valid=np.isfinite(orig).all(1)&(orig[:,2]==w['mark'][1:,3])
    distance=np.column_stack([abs(orig[:,0]+1j*orig[:,1]-z),abs(a['z'][idx]-z)])
    return dict(a=a,x=x,y=utility(distance[valid]),train=x[idx[valid]],valid=valid,
                ix=idx,z=z,old=distance[:,0])


def fit(rows):
    x=np.vstack([r['train'] for r in rows])
    y=np.vstack([r['y'] for r in rows])
    check(len(x)==len(y) and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid samples')
    forest=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=9,max_depth=14,
                               max_features=.72,random_state=71431,n_jobs=1)
    forest.fit(x,y)
    return forest


def reverse(screen):
    u=np.diff(screen[:,0]+1j*screen[:,1])
    prev,now=u[:-1],u[1:]
    rev=(abs(prev)>.25)&(abs(now)>.25)&((prev*now.conjugate()).real<-.5*abs(prev)*abs(now))
    return int(rev.sum())


def grade(ex,view):
    ix=ex['ix']
    old=(ex['old']<=5.)&ex['valid']
    pred=view[ix]
    err=abs(pred[:,0]+1j*pred[:,1]-ex['z'])
    hit=(err<=5.)&ex['valid']
    return Counter(walks=1,n=len(ix),correct=int(hit.sum()),near=int((ex['valid']&(err<=3.)).sum()),
                   losses=int((old&~hit).sum()),gains=int((hit&~old).sum()),reverse=reverse(view),
                   eligible=int(ex['valid'].sum()))


def evaluate(rows,forest):
    totals=[Counter() for _ in d.CUTS]
    predictions=forest.predict(np.vstack([r['x'] for r in rows]))
    cursor=0
    for ex in rows:
        a=ex['a']
        n=len(a['t'])
        score=predictions[cursor:cursor+n]
        cursor+=n
        for tally,cut in zip(totals,d.CUTS,strict=True):
            frac=d.request(a['x'],score,cut)
            view=d.screen(a,frac) if np.any(frac) else a['base']
            tally.update(grade(ex,view))
    return totals


def key(r,control):
    value=r['correct']+.2*r['near']-.4*r['losses']-.01*max(0,r['reverse']-control['reverse'])
    return value,-r['losses'],-r['reverse']


def main(mode):
    src=version(mode)
    files=g.ready(mode,'train')
    records=g.p.ready()
    data={}
    for site in SITES:
        rows=g.p.train(site,records)
        data[site]=[example(g.load('train-'+mode,site,i,files),w) for i,w in enumerate(rows)]
    all_rows=[r for rows in data.values() for r in rows]
    total=[Counter() for _ in d.CUTS]
    by_site={}
    for site in SITES:
        ref=[r for k,rows in data.items() if k!=site for r in rows]
        result=evaluate(data[site],fit(ref))
        for agg,tally in zip(total,result,strict=True):
            agg.update(tally)
        by_site[site]=result
        print(mode,site,[t['correct'] for t in result],flush=True)
    best=max(range(len(total)),key=lambda i:key(total[i],total[0]))
    check(all(t['walks']==311 and t['n']==4032 and t['eligible']==3958 for t in total),'Coverage')
    built=fit(all_rows)
    check(src==version(mode) and files==g.ready(mode,'train') and records==g.p.ready()
          and not weights(mode).exists(),'Inputs changed or model already fitted')
    joblib.dump(built,weights(mode),compress=1)
    save('fit-'+mode,dict(source=src,mode=mode,counts=total,sites=by_site,selected=best,cuts=d.CUTS,
                          cut=d.CUTS[best],features=int(built.n_features_in_),weights=digest(weights(mode))))
    print(mode,total[0],d.CUTS[best],total[best],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
