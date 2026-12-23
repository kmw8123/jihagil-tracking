"""Train absolute storey classifiers from local surveys, independent of barometer or labels at runtime."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import joblib
from signal_sequence import history as h,prepare as p
from sequence_match import samples
from . import LOCAL,HERE,SITES,check,stamp,digest,save,read

MODELS=('mag','radio')


def version():
    return stamp('signals.py LEVEL_PLAN.md __init__.py ../signal_sequence/prepare.py '
                 '../signal_sequence/history.py ../sequence_match/samples.py ../slot_signal/extract.py')


def magnetic(w):
    field=w['mag'].astype(float)
    ok=w['valid'].astype(bool)
    if field.shape!=(len(ok),3) or not np.isfinite(field).all():
        raise ValueError('Invalid magnetic stream')
    results=[]
    for size in (2,6,16,32):
        def total(x):
            a=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
            end=np.arange(1,len(x)+1)
            return a[end]-a[np.maximum(end-size,0)]
        count=total(ok[:,None]).clip(1)
        mean=total(field*ok[:,None])/count
        std=np.sqrt(np.maximum(0,total(field**2*ok[:,None])/count-mean**2))
        results.extend((mean,std,field-mean))
    return np.column_stack(results).astype('f4'),ok


def wireless(w,keys):
    # All registered devices detected on this tick form a single observation.
    x=np.column_stack(samples.raw(w,keys,'full'))
    pulse=x.max(1)>0
    recent=maximum_filter1d(x,size=6,axis=0,origin=2,mode='constant')
    return np.c_[h.unit(x),h.unit(recent),np.sqrt(recent)],pulse


def inputs(w,keys,mode):
    if mode not in MODELS or not np.isfinite(w['t']).all() or not np.allclose(
            np.diff(w['t']),.5,atol=1.e-6,rtol=0):
        raise ValueError('Invalid signal input')
    return magnetic(w) if mode=='mag' else wireless(w,keys)


def labels(t,y):
    j=t.searchsorted(y[:,0],side='right')-1
    if (len(j)<2 or j[0]!=-1 or (np.diff(j)<=0).any() or
            np.any(y[1:,0]-t[j[1:]]>.501) or not np.isfinite(y[:,[0,3]]).all()):
        raise ValueError('Marker time mismatch')
    out=np.full(len(t),np.nan)
    for i,(a,b) in enumerate(zip(j[:-1],j[1:],strict=True)):
        if y[i,3]==y[i+1,3]:
            out[a+1:b+1]=y[i,3]
        out[b]=y[i+1,3]
    return out,j[1:]


def example(w,keys,mode):
    x,seen=inputs(w,keys,mode)
    y,j=labels(w['t'],w['mark'])
    good=seen&np.isfinite(y)
    weight=np.ones(len(x))
    weight[j]=4.
    return x[good],y[good],weight[good],int(seen[j].sum())


def train(rows,keys,mode):
    values=[example(w,keys,mode) for w in rows]
    x,y,wt,marked=zip(*values)
    x,y,wt=map(np.concatenate,(x,y,wt))
    check(np.isfinite(x).all() and np.isfinite(y).all(),'Invalid inputs')
    m=None
    if len(np.unique(y))>1:
        m=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=3,max_depth=19,
            max_features='sqrt',class_weight='balanced',random_state=71445,n_jobs=1)
        m.fit(x,y,sample_weight=wt)
    return m,dict(rows=len(x),features=x.shape[1],labeled=sum(marked),
                  classes=len(np.unique(y)),trees=0 if m is None else len(m.estimators_))


def path(site):
    check(site in SITES,'Unknown training site')
    return LOCAL/'signals'/(site+'.joblib')


def fit(site):
    with threadpool_limits(limits=1):
        manifest=p.ready()
        rows=p.train(site,manifest)
        keys=h.channels(rows)
        data={'keys':keys}
        stats=dict(walks=len(rows),marks=sum(len(w['mark'])-1 for w in rows))
        for kind in MODELS:
            data[kind],stats[kind]=train(rows,keys,kind)
        f=path(site)
        check(not f.exists() and p.ready()==manifest,'Changed training cache')
        joblib.dump(data,f,compress=2)
        print(site,stats,flush=True)
        return stats|dict(sha=digest(f))


def load(site):
    info=read('trained')
    check(info['source']==version() and info['sites'][site]['sha']==digest(path(site)),
          'Unrecognized local weights')
    return joblib.load(path(site))


def main():
    src=version()
    check(not (HERE/'trained.json').exists() and not LOCAL.is_relative_to(HERE.parent),'Existing weights')
    (LOCAL/'signals').mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=dict(zip(SITES,pool.map(fit,SITES),strict=True))
    check(src==version() and sum(row['walks'] for row in results.values())==311 and
          sum(row['marks'] for row in results.values())==4032,'Training counts')
    save('trained',dict(source=src,sites=results))


if __name__=='__main__':
    main()
