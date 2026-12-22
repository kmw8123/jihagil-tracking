"""Fit location likelihoods from pairs of independently measured training anchors."""
from collections import Counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from aihub71420.advantage_data import sessions
from corridor_bank.crossfit import split_indices
from . import history as h,prepare as p,pair

WEIGHTS=p.OUT/'rank.joblib'


def version():
    return {k:p.hashfile(p.HERE/(k+'.py')) for k in ('train','history','pair')}|dict(input=p.version())


def examples(year,files):
    rows=p.train(year,files)
    markers=[r['mark'] for r in rows]
    train={True:[],False:[]}
    summary={}
    for tag,fn in [('route',split_indices),('session',sessions)]:
        count=Counter()
        seen=set()
        for _,ref,query in fn(markers):
            if set(query)&set(ref) or set(query)&seen or len(query)+len(ref)!=len(rows):
                raise ValueError('Contaminated train split')
            seen.update(query)
            keys=h.channels([rows[j] for j in ref])
            bank=h.join([h.marker(rows[j],keys) for j in ref])
            x=h.join([h.marker(rows[j],keys) for j in query])
            count.update(measurements=len(x['z']),walks=len(query))
            for enabled in train:
                for sl,z,ok,a in pair.batches(x,bank,enabled):
                    dist=abs(z-x['z'][sl,None])
                    # Optimize a high value near 0 to 3 m, lower around 5 m, near zero past 8 m.
                    y=.65*np.exp(-.5*(dist/3.2)**2)+.35*(dist<=5.)
                    train[enabled].append((a[ok],y[ok]))
                    if enabled:
                        count.update(pairs=int(ok.sum()),near_pairs=int((ok&(dist<=5.)).sum()),
                            available=int(np.any(ok&(dist<=5.),1).sum()))
        if len(seen)!=len(rows):
            raise ValueError('Incomplete training split')
        summary[tag]=dict(count)
    return {k:tuple(np.concatenate(a) for a in zip(*v)) for k,v in train.items()},summary


def fit(rows,enabled):
    x,y=[np.concatenate(a) for a in zip(*(r[enabled] for r in rows))]
    model=HistGradientBoostingRegressor(max_leaf_nodes=18,min_samples_leaf=45,
       learning_rate=.085,max_iter=90,early_stopping=False,random_state=714251,l2_regularization=2.5)
    return model.fit(x,y),dict(features=x.shape[1],pairs=len(y))


def main():
    src=version()
    files=p.ready()
    meta=dict(source=src,training={},models={})
    rows=[]
    for year in p.YEARS:
        data,s=examples(year,files)
        meta['training'][year]=s
        rows.append(data)
        print(year,s,flush=True)
    models={}
    for key,on in [('joint',True),('motion',False)]:
        models[key],meta['models'][key]=fit(rows,on)
    if version()!=src:
        raise ValueError('Source changed')
    joblib.dump(models,WEIGHTS)
    meta['weights']=p.hashfile(WEIGHTS)
    p.dump('training',meta)
    print(meta['models'])


def trained():
    m=p.read('training')
    if m['source']!=version() or m['weights']!=p.hashfile(WEIGHTS):
        raise ValueError('Model version mismatch')
    return m,joblib.load(WEIGHTS)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
