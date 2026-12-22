"""Learn incremental value over keeping the current point using route-excluded screens."""
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from tracking.train import xy
from corridor_bank.crossfit import split_indices
from . import control as c,atlas,evidence as e

MODEL=c.OUT/'field.joblib'


def version():
    return dict(atlas=atlas.version(),previous=c.source(),
        **{k:c.hashfile(c.HERE/(k+'.py')) for k in ('train','evidence')})


def check():
    ctrl=c.load('control')
    maps=c.load('atlas')
    if ctrl['source']!=c.source() or maps['source']!=atlas.version():
        raise ValueError('Rebuild frozen streams and raster layers')
    return ctrl,maps


def examples(ctrl,maps,year):
    marks=list(c.train_fixes(year))
    batches=[]
    total=Counter()
    for fold,ref,held in split_indices(marks):
        if set(ref)&set(held):
            raise ValueError('Map contains held walk')
        layers=atlas.load(year,fold,maps)
        for i in held:
            y=marks[i]
            w=c.inputs((year,'train',i),ctrl['files'])
            x=xy(y[1:],w['origin'])
            z=x[:,0]+1j*x[:,1]
            t=w['t'].searchsorted(y[1:,0],side='right')-1
            if (t<0).any() or (y[1:,0]-w['t'][t]>.501).any():
                raise ValueError('Clock mismatch')
            total.update(walks=1,measurements=len(t))
            for name in ('on','off'):
                s=w[name]
                total.update(missing_ticks=int((~np.isfinite(s).all(1)).sum()))
                for idx,(poses,features,n,ok,_) in e.batches(layers,s,w['v'],t):
                    same=s[t[idx],2]==y[idx+1,3]
                    use=ok&same
                    if not use.any():
                        continue
                    err=abs(poses[use]-z[idx[use],None])
                    gain=e.utility(err)
                    gain-=gain[:,0:1]
                    batches.append((features[use],gain,err))
                    total.update(examples=int(use.sum()),correct=int((err[:,0]<=5.).sum()),
                        available=int((err.min(1)<=5.).sum()))
    return tuple(np.concatenate(g) for g in zip(*batches)),n,total


def fit(x,y):
    # Calibrated against the current state. Each measurement has the same candidate count.
    model=HistGradientBoostingRegressor(max_leaf_nodes=12,max_iter=55,learning_rate=.08,
        min_samples_leaf=80,early_stopping=False,l2_regularization=4.,random_state=714266)
    return model.fit(x.reshape(-1,x.shape[-1]),y.ravel())


def data(rows,wall,n):
    x,y,err=(np.concatenate(a) for a in zip(*rows))
    if wall:
        return x,y,err
    return x[:,:e.N_INERTIAL,:n],y[:,:e.N_INERTIAL],err[:,:e.N_INERTIAL]


def validation(model,group,wall,n):
    x,y,err=data([group],wall,n)
    v=model.predict(x.reshape(-1,x.shape[-1])).reshape(y.shape)
    # Static per-marker diagnostic only, not a display replay or a deployment threshold.
    move=(v-v[:,:1]).argmax(1)
    use=(v-v[:,:1]).max(1)>.06
    before=err[:,0]<=5
    after=err[np.arange(len(err)),move]<=5
    return dict(total=len(err),proposed=int(use.sum()),gains=int((use&~before&after).sum()),
                losses=int((use&before&~after).sum()))


def main():
    src=version()
    ctrl,maps=check()
    rows={}
    models={}
    log=dict(source=src,buildings={},excluded={},models={})
    for year in atlas.YEARS:
        a,n,summary=examples(ctrl,maps,year)
        rows[year]=a
        log['buildings'][year]=summary
        print(year,summary,flush=True)
    for wall,name in [(False,'inertial'),(True,'joint')]:
        stats={}
        for held in rows:
            x,y,_=data([r for year,r in rows.items() if year!=held],wall,n)
            stats[held]=validation(fit(x,y),rows[held],wall,n)
        log['excluded'][name]=stats
        x,y,_=data(list(rows.values()),wall,n)
        models[name]=fit(x,y)
        log['models'][name]=dict(examples=len(x),candidates=x.shape[1],features=x.shape[2])
        print(name,log['models'][name],stats,flush=True)
    if version()!=src:
        raise ValueError('Source changed')
    joblib.dump(models,MODEL)
    log['weights']=c.hashfile(MODEL)
    c.save('training',log)


def trained():
    info=c.load('training')
    if info['source']!=version() or info['weights']!=c.hashfile(MODEL):
        raise ValueError('Retrain correction models')
    return info,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
