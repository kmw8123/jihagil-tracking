"""Refit both models without either repeated parent log."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import joblib
from niloc_motion import run, LOCAL, write, digest
from . import split, radio, HERE, read, stamps

WEIGHTS=LOCAL/'radio-bundle.joblib'


def source():
    return split.source() | stamps('split.json train.py scans.py radio.py __init__.py '
         '../niloc_motion/features.py ../niloc_motion/run.py ../niloc_motion/lock.json '
         '../niloc_motion/internal.json ../tracking/motion.py')


def load():
    info=read('fit')
    if info['source']!=source() or digest(WEIGHTS)!=info['weights']:
        raise ValueError('Changed fit')
    return joblib.load(WEIGHTS)


def inertial(rows):
    use={(s,k) for s,k,_ in rows}
    x,y=[],[]
    for site,k,data in run.read('fit'):
        if (site,k) not in use:
            continue
        delta=np.diff(run.truth(site,k,data['t']),prepend=0j)*data['ref'].conj()
        x.append(data['x'])
        y.append(np.c_[delta.real,delta.imag])
    if len(x)!=len(rows):
        raise ValueError('Missing inertial examples')
    x,y=np.vstack(x),np.vstack(y)
    mean,std=x.mean(0),x.std(0).clip(.001)
    tree=ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=10,
          max_features=32,random_state=2606,n_jobs=1).fit(((x-mean)/std).clip(-6.,6.),y)
    return (mean,std,tree),len(x)


def motion(model,data):
    mean,std,tree=model
    value=tree.predict(((data['x']-mean)/std).clip(-6.,6.))
    return data['ref']*(value[:,0]+1j*value[:,1])


def main():
    src=source()
    old=run.check()
    if old['selected']!='trees':
        raise ValueError('Changed motion selection')
    keep=split.groups()['fit']
    imu,n=inertial(keep)
    print('Inertial training',len(keep),n,flush=True)
    maps=radio.prepare(keep)
    net,stats=radio.fit(maps)
    print(stats,flush=True)
    if src!=source():
        raise ValueError('Changed sources')
    if (HERE/'fit.json').exists():
        raise ValueError('Fit frozen')
    joblib.dump((imu,maps,net),WEIGHTS,compress=1)
    write(HERE/'fit.json',dict(source=src,records=len(keep),seconds=n,weights=digest(WEIGHTS),maps=stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
