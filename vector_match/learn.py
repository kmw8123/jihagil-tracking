"""Learn alignment reliability from other paths and temporally isolated revisits."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from field16 import portable, prepare
from . import arc, build, other, HERE, stamps
from .sensors import sv, LOCAL

WIDTH=18


def version():
    return other.source() | stamps('learn.py other.json ../field16/portable.py '
                 '../field16/magnetic.py ../field16/prepare.py ../uah_trial/calibration.py '
                 '../outage/cache.py ../outage/rotations.py ../tracking/train.py')


def ranges(n):
    # A 60-second query, separated from the rest of the same recording
    # by a 90-second guard on either side. No cross-device copy.
    for a in range(0,n,120):
        b=min(n,a+120)
        yield a,b,max(0,a-180),min(n,b+180)


def revisit(i):
    a=prepare.load(i)
    data=arc.training(i,a['origin'])
    _,h,z,f,q,_=data
    step=build.steps(i,a)
    xp=[]
    dp=[]
    for left,right,before,after in ranges(len(q)):
        valid=q.copy()
        valid[before:after]=0.
        grouped={k:[] for k in range(4)}
        for level,b in arc.survey_blocks((*data[:4],valid,data[-1]),0):
            grouped[level].append(b)
        bank={k:arc.pack(b) for k,b in grouped.items() if b}
        sl=slice(left,right)
        obs=(np.where(q[sl]>0.,f[sl],-1.),a['field'][sl,0],h[sl],step[sl])
        pos,x=build.run(bank,obs,True)
        ok=(x[:,:,0]>0)&(q[sl,None]>.30)
        xp.append(x[ok])
        dp.append(abs(pos-z[sl,None])[ok])
    return np.vstack(xp),np.concatenate(dp)


def pool():
    rows={}
    for i in sv.ALL:
        for r in sv.ROUTES:
            if i[0]!=r:
                info=build.load(build.fit_file(i,r),'learn')
                rows[i,r]=info['x'],info['d']
    with ProcessPoolExecutor(max_workers=3) as ex:
        for i,arr in zip(sv.ALL,ex.map(revisit,sv.ALL),strict=True):
            rows[i,i[0]]=arr
            print('Revisit',i,len(arr[1]),int((arr[1]<=5.).sum()),flush=True)
    return rows


def examples(rows,omit):
    parts=[(x,d) for (i,r),(x,d) in rows.items() if omit not in (i[0],r)]
    if not parts:
        raise ValueError('Insufficient training routes')
    return np.vstack([p[0] for p in parts]),np.concatenate([p[1] for p in parts])


def fit(x,d):
    if (x.shape!=(len(d),WIDTH) or not np.isfinite(x).all() or not np.isfinite(d).all()
            or (d<=5.).sum()<25):
        raise ValueError('Insufficient finite training comparisons')
    y=.6*(d<=5.)+.4*np.exp(-.5*(d/3.5)**2)
    return HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=9,min_samples_leaf=55,
        learning_rate=.07, l2_regularization=3., random_state=236, early_stopping=False).fit(x,y)


def file(omit):
    return LOCAL/f'score-{omit}.npz'


def train():
    src=version()
    rows=pool()
    ext=[other.load(year) for year in other.YEARS]
    tx,td=np.vstack([k for k,_ in ext]),np.concatenate([k for _,k in ext])
    folds={}
    for omit in (*sv.ROUTES,None):
        xr,dr=examples(rows,omit)
        x,d=np.vstack([tx,xr]),np.concatenate([td,dr])
        net=fit(x,d)
        path=file(omit)
        portable.Trees.encode(net).write(path)
        replay=portable.Trees.read(path)
        for start in range(0,len(x),1024):
            batch=x[start:start+1024]
            np.testing.assert_allclose(replay.predict(batch),net.predict(batch),atol=1.e-12,rtol=0.)
        folds[str(omit)]=dict(routes=[r for r in sv.ROUTES if r!=omit],rows=len(x),
                local=len(xr),local_close=int((dr<=5.).sum()),source_rows=len(tx),
                close=int((d<=5.).sum()),sha=sv.train.digest(path))
        print(omit,len(x),int((d<=5.).sum()),flush=True)
    stats={str(r)+'_'+str(k):dict(rows=len(d),close=int((d<=5.).sum()))
           for r in sv.ROUTES for k in sv.ROUTES
           for d in (np.concatenate([rows[i,k][1] for i in sv.ALL if i[0]==r]),)}
    if src!=version():
        raise ValueError('Model inputs changed')
    sv.train.dump(HERE/'fit.json',dict(source=src,folds=folds,surveys=stats))


def load(i):
    info=sv.train.jsonfile(HERE/'fit.json')
    fold=i[0] if i in sv.ALL else None
    path=file(fold)
    if info['source']!=version() or sv.train.digest(path)!=info['folds'][str(fold)]['sha']:
        raise ValueError('Refit')
    return portable.Trees.read(path)


if __name__=='__main__':
    train()
