"""Supervise at measured markers only. No target coordinates are used at replay time."""
from collections import Counter
import numpy as np
from sklearn import __version__
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from magnetic_path.fit import serialize
from future_risk import trees
from . import grids,model as m,check,read,stamp,save,SITES,CUTS


def version():
    return grids.version('train')|stamp('train.json fit.py model.py ../future_risk/trees.py '
           '../survey_mix/fit.py ../route_transfer/online.py')


def examples(w,y,truth):
    target=w['t'].searchsorted(y[:,0],side='right')-1
    check((target>=0).all() and (y[:,0]-w['t'][target]<=.501).all(),'Mark outside clock')
    correct=w['floor'][target]==y[:,3]
    k=target[correct]
    # Exactly the same as the streaming scorer. The odd half tick can only advance
    # the even fix with v. It cannot rescore the candidate or cross a floor change.
    even=k-k%2
    x,idx,z=m.candidates(w,even)
    eligible=even[idx]>=m.clock(w)[k[idx]]
    x,idx,z=x[eligible],idx[eligible],z[eligible]
    u=w['v'].cumsum()
    error=abs(z+u[k[idx]]-u[even[idx]]-truth[correct][idx])
    tally=Counter(walks=1,ticks=len(w['t']),marks=len(y),eligible=len(k),samples=len(idx),
                  covered=len(np.unique(idx)),available=len(np.unique(idx[error<=5.])))
    weight=1./np.bincount(idx,minlength=len(k))[idx]
    return tally,(x,idx,error,weight)


def collect():
    p=grids.p
    files=p.ready()
    counts={s:Counter() for s in SITES}
    rows={s:[] for s in SITES}
    for s,i,w in grids.walks('train'):
        path=p.path((s,'train',i))
        check(grids.digest(path)==files[path.name],'Changed marker file')
        with np.load(path,allow_pickle=False) as a:
            np.testing.assert_array_equal(a['t'],w['t'])
            np.testing.assert_array_equal(a['v'],w['v'])
            tally,(x,idx,r,weight)=examples(w,a['mark'][1:],a['z'][1:])
        rows[s].append((x,idx+counts[s]['eligible'],r,weight))
        counts[s].update(tally)
    blocks={s:tuple(np.concatenate(a) for a in zip(*pieces,strict=True)) for s,pieces in rows.items()}
    return counts,blocks


def fit(blocks,exclude):
    data=[d for s,d in blocks.items() if s!=exclude]
    x,_,error,w=[np.concatenate(p) for p in zip(*data,strict=True)]
    check(x.shape==(len(error),m.WIDTH) and np.isfinite(error).all() and (w>0).all(),'Shape')
    model=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=10,min_samples_leaf=85,
       learning_rate=.07,l2_regularization=5.,random_state=714278,early_stopping=False)
    return model.fit(x,error<=5.,sample_weight=w/w.mean())


def curve(net,block,n):
    x,idx,r,_=block
    p=net.predict_proba(x)[:,1]
    d,q=m.select(p,idx,r.astype(complex),n)
    out={}
    for cut in CUTS:
        selected=q>=cut
        use=abs(d[selected])
        out[str(cut)]=dict(accepted=int(selected.sum()),pass3=int((use<=3.).sum()),
                           pass5=int((use<=5.).sum()),over15=int((use>15.).sum()))
    return out


def choose(pooled):
    for cut in CUTS:
        a=pooled[str(cut)]
        if a['accepted']>=150 and 20*a['pass5']>=19*a['accepted']:
            return cut
    return CUTS[-1]


def main():
    src=version()
    stats,blocks=collect()
    total=sum(stats.values(),Counter())
    print('train',dict(total),flush=True)
    check((total['walks'],total['ticks'],total['marks'],total['eligible'])==(311,139021,4032,3958),'Coverage')
    folds={}
    for site in SITES:
        net=fit(blocks,site)
        folds[site]=curve(net,blocks[site],stats[site]['eligible'])
        print(site,folds[site]['0.8'],flush=True)
    pooled={str(q):sum((Counter(d[str(q)]) for d in folds.values()),Counter()) for q in CUTS}
    cut=choose(pooled)
    net=fit(blocks,None)
    bank=serialize(net,'risk')
    maximum=max(float(abs(net.predict_proba(x)[:,1]-trees.predict(bank,x)).max()) for x,*_ in blocks.values())
    check(maximum<=1.e-12 and src==version(),'Inconsistent classifier')
    save('weights',dict(source=src,threshold=cut,model=bank))
    save('fit',dict(source=src|stamp('weights.json'),threshold=cut,sklearn=__version__,max_abs=maximum,
                    sites=stats,total=total,folds=folds,summary=pooled))
    print('cut',cut,pooled,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
