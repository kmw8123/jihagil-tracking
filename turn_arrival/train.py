"""Group by whole routes before fitting; calibrate once on held training routes."""
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from corridor_bank.crossfit import split_indices
from .imu import events,counts
from .storage import (SITE,OUT,WEIGHTS,save,version,ref,features,describe,
                      train_fixes,get,manifest,read,hashfile)

GRID=(.18,.25,.32,.4,.5,.6,.7)


def labels(ticks,end,sign):
    target=np.zeros(ticks,int)
    for i,d in zip(end,sign,strict=True):
        region=slice(max(0,i-14),i+3)
        if target[region].any():
            raise ValueError('Ambiguous adjacent observations')
        target[region]=d
    return target


def rows(marks):
    sig=manifest()
    for i,y in enumerate(marks):
        job=(SITE,'train',i)
        d=get(job,sig)
        t=d['t']
        x=describe(*features(job,t))
        end,sign=ref(y,t)
        target=labels(len(t),end,sign)
        yield x,target,end,sign


def fit(data,chosen):
    x=np.vstack([data[i][0] for i in chosen])
    y=np.concatenate([data[i][1] for i in chosen])
    model=ExtraTreesClassifier(n_estimators=80,min_samples_leaf=5,max_depth=18,
        max_features='sqrt',class_weight={-1:2.,0:1.,1:2.},n_jobs=1,random_state=27019)
    model.fit(x,y)
    np.testing.assert_array_equal(model.classes_,[-1,0,1])
    return model


def merit(row):
    return 2*row['timely']+row['late']-2*row['extra']


def train():
    src=version('train')
    marks=list(train_fixes(SITE))
    data=list(rows(marks))
    seen=set()
    cv=[Counter() for _ in GRID]
    stats=[]
    for s,train_idx,query in split_indices(marks):
        if seen.intersection(query):
            raise ValueError('Duplicate query')
        seen.update(query)
        model=fit(data,train_idx)
        info=Counter(walks=len(query))
        for i in query:
            x,y,end,sign=data[i]
            info.update(frames=len(x),events=len(end))
            p=model.predict_proba(x)
            for cut,c in zip(GRID,cv,strict=True):
                c.update(counts(events(p,cut),end,sign))
        stats.append(info)
        print(s,info,flush=True)
    if len(seen)!=89 or sum(s['events'] for s in stats)!=192:
        raise ValueError('Changed cohort')
    for cut,c in zip(GRID,cv,strict=True):
        print(cut,c,flush=True)
    index=max(range(len(cv)),key=lambda j:(merit(cv[j]),-cv[j]['extra'],GRID[j]))
    model=fit(data,np.arange(len(data)))
    OUT.mkdir(parents=True,exist_ok=True)
    if src!=version('train'):
        raise ValueError('Model changed')
    joblib.dump(model,WEIGHTS,compress=3)
    save('training',dict(source=src,folds=stats,grid=GRID,validation=cv,
         features=model.n_features_in_,chosen=GRID[index],weights=hashfile(WEIGHTS)))
    print('threshold',GRID[index],flush=True)


def trained():
    meta=read('training')
    if meta['source']!=version('train') or meta['weights']!=hashfile(WEIGHTS):
        raise ValueError('Changed training')
    return meta,joblib.load(WEIGHTS)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        train()
