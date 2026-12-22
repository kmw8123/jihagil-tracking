"""After training-fold analysis: detect turn direction separately from vertical direction."""
from collections import Counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_bank.crossfit import split_indices
from . import train
from .imu import events,counts
from .storage import (SITE,OUT,pm,save,version,ref,features,describe,
                      train_fixes,get,manifest,read,hashfile)

MODEL=OUT/'winding.joblib'


def signature():
    return version('train','winding')


def signs(t,y,turn):
    j=t.searchsorted(y[:,0],side='right')
    net=np.diff(np.cumsum(np.r_[0.,turn])[j])/np.pi
    use=np.diff(y[:,3])!=0
    return net[use],np.sign(net[use]).astype(int)


def fit():
    src=signature()
    sig=manifest()
    marks=list(train_fixes(SITE))
    data=[]
    for i,y in enumerate(marks):
        job=(SITE,'train',i)
        t=get(job,sig)['t']
        args=features(job,t)
        x=describe(*args)
        end,direction=ref(y,t)
        net,winding=signs(t,y,args[1])
        if np.any(winding==0):
            raise ValueError('Unresolved winding in training')
        target=train.labels(len(t),end,winding)
        data.append((x,target,end,winding,net*direction))
    cv=[Counter() for _ in train.GRID]
    stats=[]
    for s,idx,query in split_indices(marks):
        model=train.fit(data,idx)
        med=np.concatenate([data[i][4] for i in query])
        stats.append(dict(count=len(med),positive=int((med>0.).sum()),
                          median_pi=round(float(np.median(med)),3) if len(med) else None))
        for i in query:
            x,y,end,winding,_=data[i]
            p=model.predict_proba(x)
            for cut,c in zip(train.GRID,cv,strict=True):
                c.update(counts(events(p,cut),end,winding))
        print(s,stats[-1],flush=True)
    for cut,c in zip(train.GRID,cv,strict=True):
        print(cut,c,flush=True)
    index=max(range(len(cv)),key=lambda j:(train.merit(cv[j]),-cv[j]['extra'],train.GRID[j]))
    model=train.fit(data,np.arange(len(data)))
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,MODEL,compress=3)
    if src!=signature():
        raise ValueError('Changed winding source')
    save('winding',dict(source=src,folds=stats,grid=train.GRID,validation=cv,
         features=model.n_features_in_,chosen=train.GRID[index],weights=hashfile(MODEL)))
    print('threshold',train.GRID[index],flush=True)


def trained():
    meta=read('winding')
    if meta['source']!=signature() or meta['weights']!=hashfile(MODEL):
        raise ValueError('Changed winding weights')
    return meta,joblib.load(MODEL)


def path(job):
    if job not in pm.jobs() or job[0]!=SITE:
        raise ValueError('Only development site')
    return OUT/f'winding-{job[2]}.npz'


def predict():
    src=signature()
    sig=manifest()
    meta,model=trained()
    log=dict(source=src,weights=meta['weights'],files={},frames=0,checks=0)
    for job in pm.jobs():
        if job[0]!=SITE:
            continue
        t=get(job,sig)['t']
        args=features(job,t)
        p=model.predict_proba(describe(*args))
        e=events(p,meta['chosen'])
        for n in (len(p)//3,2*len(p)//3,len(p)-1):
            early=describe(*(z[:n] for z in args))
            a=model.predict_proba(early)
            np.testing.assert_array_equal(a,p[:n])
            np.testing.assert_array_equal(events(a,meta['chosen']),e[:n])
            log['checks']+=1
        f=path(job)
        np.savez(f,prob=p,signal=e)
        log['files'][f.name]=hashfile(f)
        log['frames']+=len(p)
    if src!=signature() or len(log['files'])!=24 or log['frames']!=31386 or log['checks']!=72:
        raise ValueError('Incomplete replay')
    save('wind_pred',log)
    print(log['frames'],log['checks'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit()
        predict()
