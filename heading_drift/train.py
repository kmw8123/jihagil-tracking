"""Fit on train trajectories only and export numeric arrays without a pickle."""
from .arbiter import options,pack,infer,HERE
from .run import site,read_local,encode,channels,xy,load_geo,connections,ROOT,dump,checksum,verify,signature
from concurrent.futures import ProcessPoolExecutor
from tracking.source import LOCAL
from tracking.evaluate import evaluate
from floorflow.v3 import infer as floor
from functools import lru_cache
import numpy as np

def inputs():
    for name,r in read_local('train'):
        yield '2018',name,r
    for yr in ('2019','2020','2022','2025'):
        for path in sorted((LOCAL/yr/'train').glob('train-*.npz')):
            yield yr,path.name,None

@lru_cache(None)
def geo(yr):
    return site() if yr=='2018' else (load_geo(yr),connections(yr))

def label(e):
    return .5*(e<=5.)+.5/(1.+(e/5.)**2)

def one(job):
    yr,name,x=job
    g,links=geo(yr)
    if yr=='2018':
        raw={k:x[k] for k in ('ACCE','GYRO','GNSS','PRES')}
        y=x['POSI']
        o=encode(raw,y[0,0])
        a=x['AHRS']
    else:
        assert name.startswith('train-')
        def get(sub):
            with np.load(LOCAL/yr/sub/name,allow_pickle=False) as f:return dict(f)
        raw=get('train')
        y=raw.pop('POSI')
        a=get('ahrs')['a']
        o=get('features')
    s=y[0].copy()
    d=channels(raw,o,s,g,a)
    d['floor']=floor(raw,o,s,g,a)
    base,direct,X=options(o,d,s,a,g,links)
    t=d['t']
    errors=[evaluate(t,p,y,g['origin'])[:,0] for p in (base,direct)]
    ix=t.searchsorted(y[1:,0],side='right')-1
    keep=np.isfinite(errors).all(0)
    z=label(errors[1])-label(errors[0])
    return yr,X[ix[keep]],z[keep]

def keys():
    return dict(signature(),**{n:checksum(ROOT/n) for n in ('heading_drift/train.py',
                'heading_drift/arbiter.py','heading_drift/LEARN.md')})
if __name__=='__main__':
    from sklearn.ensemble import ExtraTreesRegressor
    import sklearn
    if (HERE/'rank.npz').exists():raise FileExistsError('Use a new working copy')
    verify(HERE/'fit_lock.json',keys())
    jobs=list(inputs())
    assert len(jobs)==311,len(jobs)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for i,r in enumerate(pool.map(one,jobs)):
            rows.append(r)
            if i%50==0:print('Train trajectories',i+1,flush=True)
    X=np.vstack([x for yr,x,y in rows])
    z=np.concatenate([y for yr,x,y in rows])
    w=np.concatenate([np.ones(len(y))/max(1,len(y)) for yr,x,y in rows])
    model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=10,max_depth=8,
            max_features=.65,random_state=3941,n_jobs=1)
    model.fit(X,z,sample_weight=w)
    exported=pack(model)
    delta=float(abs(infer(X,exported)-model.predict(X)).max())
    assert delta<1.e-7
    np.savez_compressed(HERE/'rank.npz',**exported)
    stats={yr:dict(records=sum(t==yr for t,x,y in rows),
                    labels=sum(len(y) for t,x,y in rows if t==yr)) for yr in sorted(set(t for t,x,y in rows))}
    info=dict(sklearn=sklearn.__version__,features=X.shape[1],labels=len(z),records=len(rows),
              export_error=delta,source=stats,sha256=checksum(HERE/'rank.npz'))
    dump(HERE/'fit.json',info)
    print(info)
