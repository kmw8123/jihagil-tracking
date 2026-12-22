"""An auxiliary grid fitted without any absolute inertial bearing or magnetic signal."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .train import (prepare,pack,infer,ExtraTreesClassifier,DEPTH,OUT,YEARS,load,verify,checksum,ROOT,HERE)


def features(x,radio):
    tail=x[:,-12:].reshape(len(x),3,4)
    return np.column_stack([radio,tail[:,:,2:].reshape(len(x),6)]).astype('f4')


def model_path(yr):
    if yr not in YEARS:raise ValueError(yr)
    return OUT/yr/'orbit.npz'


def fit(yr):
    x,r,w,y,ready=prepare(yr)
    if not ready.any():return {'supported':0}
    z=features(x[ready],r[ready])
    keep=np.ptp(z,axis=0)>1.e-7
    u=z[:,keep]
    clf=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
              random_state=61043,n_jobs=1,class_weight='balanced')
    clf.fit(u,y[ready],sample_weight=w[ready])
    m=pack(clf)
    m['cls']=clf.classes_[m['cls']].astype('i2')
    m['shape'][1]=int(y.max()+1)
    m['keep']=keep
    v=u[::max(1,len(u)//400)]
    np.testing.assert_allclose(infer(m,v)[:,clf.classes_],clf.predict_proba(v),rtol=0.,atol=1.e-10)
    dest=model_path(yr)
    if dest.exists():
        old=load(dest)
        for k in m:np.testing.assert_array_equal(m[k],old[k])
    else:np.savez_compressed(dest,**m)
    print(yr,len(u),flush=True)
    return dict(samples=len(u),supported=len(clf.classes_),sha256=checksum(dest))


def lock():
    return {n:checksum(ROOT/n) for n in ('slot_signal/ORBIT.md','slot_signal/orbit_fit.py',
          'slot_signal/training_lock.json','slot_signal/training.json','slot_signal/validation.json')}


if __name__=='__main__':
    verify(HERE/'orbit_train_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'orbit_train.json',dict(zip(YEARS,pool.map(fit,YEARS),strict=True)))
