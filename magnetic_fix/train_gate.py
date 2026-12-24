"""Compare fixed session-matched and older proxy baselines under the same training code."""
from collections import Counter
import sys
import numpy as np
from sklearn import __version__
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from matched_prior import fixed
from magnetic_path.fit import grade,serialize
from future_risk import trees
from . import gate as g,stream,grids,stamp,save,SITES,check

KINDS=('session','archive')


def version(kind):
    check(kind in KINDS,'Proxy name')
    dep='../same_field/cache.py ../same_field/session.json' if kind=='session' else '../matched_prior/fixed.py'
    return stream.version()|stamp('stream.json CALIBRATION.md gate.py train_gate.py ../coast_choice/fit.py '+dep)


def baseline(kind):
    if kind=='session':
        from same_field import cache
        yield from cache.walks()
    else:
        check(kind=='archive','Unknown proxy')
        keys=fixed.sv.ready()['files']
        for site in SITES:
            for i in range(grids.p.N[site]):
                a=fixed.get(site,i,keys)
                yield site,i,dict(t=a['t'],base=a['phone_s'])


def collect(kind):
    reports={s:Counter() for s in SITES}
    walks={s:[] for s in SITES}
    blocks={s:[] for s in SITES}
    files=grids.p.ready()
    for (site,i,w),(s,j,b) in zip(stream.walks('train'),baseline(kind),strict=True):
        check((site,i)==(s,j),'Reordered inputs')
        np.testing.assert_array_equal(w['t'],b['t'])
        np.testing.assert_array_equal(w['floor'],b['base'][:,2])
        t=w['t']
        data=g.features(w,b['base'],np.zeros(len(t),bool))
        path=grids.p.path((s,'train',i))
        check(grids.digest(path)==files[path.name],'Changed survey')
        with np.load(path,allow_pickle=False) as d:
            y,truth=d['mark'][1:],d['z'][1:]
        x,r=g.labels(w,data,y,truth)
        walks[s].append((data,t,y,truth))
        blocks[s].append((x,r))
        reports[s].update(walks=1,ticks=len(t),marks=len(y),samples=len(x),opportunities=len(data['row']),
                          positive=int((r>0.).sum()),negative=int((r<0.).sum()))
    return reports,walks,{s:tuple(np.concatenate(col) for col in zip(*a,strict=True)) for s,a in blocks.items()}


def fit(blocks,skip):
    x,r=[np.concatenate(col) for col in zip(*(a for s,a in blocks.items() if s!=skip),strict=True)]
    check(len(x)>0 and x.shape==(len(r),g.WIDTH) and np.isfinite(r).all(),'No training features')
    net=HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=7,min_samples_leaf=16,
           learning_rate=.065,l2_regularization=4.,early_stopping=False,random_state=714279)
    return net.fit(x,r)


def calibrate(net,rows):
    totals={str(c):Counter() for c in g.CUTS}
    scores=net.predict(np.concatenate([d['x'] for d,*_ in rows]))
    at=0
    for d,t,y,truth in rows:
        n=len(d['x'])
        p=scores[at:at+n]
        at+=n
        for cut in g.CUTS:
            dest,enabled=g.screen(d,p,cut)
            if cut==g.CUTS[-1]:
                np.testing.assert_array_equal(dest,d['base'])
            c=totals[str(cut)]
            c.update(grade(d['base'],dest,t,y,truth))
            c.update(enabled=enabled)
    return totals


def choose(folds):
    def key(c):
        r=[Counter(a[str(c)]) for a in folds.values()]
        return tuple(sum(sign*s[m]/s['marks'] for s in r) for m,sign in
                     (('pass5',1),('loss',-1),('pass3',1)))+(c,)
    return max(g.CUTS,key=key)


def main(kind):
    src=version(kind)
    stats,walks,blocks=collect(kind)
    counts=sum(stats.values(),Counter())
    check((counts['walks'],counts['ticks'],counts['marks'])==(311,139021,4032),'Training coverage')
    print(kind,dict(counts),flush=True)
    folds={}
    for site in SITES:
        folds[site]=calibrate(fit(blocks,site),walks.pop(site))
        print(kind,site,[d['pass5'] for d in folds[site].values()],flush=True)
    cut=choose(folds)
    total={str(c):sum((f[str(c)] for f in folds.values()),Counter()) for c in g.CUTS}
    net=fit(blocks,None)
    bank=serialize(net,'gate')
    x=np.concatenate([a[0] for a in blocks.values()])
    err=float(abs(net.predict(x)-trees.predict(bank,x)).max())
    check(err<1.e-12 and src==version(kind),'Model changed')
    save('gate-'+kind,dict(source=src,model=bank,kind=kind,threshold=cut))
    save('calibration-'+kind,dict(source=src|stamp('gate-'+kind+'.json'),kind=kind,
         threshold=cut,max_abs=err,sites=stats,total=counts,folds=folds,summary=total,sklearn=__version__))
    print(kind,cut,dict(total[str(cut)]),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
