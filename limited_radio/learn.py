"""Train a separate Wi-Fi-free specialist on the two public BLE survey buildings."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from signal_match.features import build
from signal_match.train import source
from signal_match.extract import target
from signal_match.tree import pack,infer,DEPTH
from walking_signal.fit import (ROOT,PRIVATE,train_fixes,motion_file,load,save,
    targets,features,checksum,verify,N)

HERE=Path(__file__).resolve().parent
SITES=('2022','2025')


def filename(year):
    if year not in SITES:raise ValueError('No BLE training data for this venue')
    return HERE/f'ble_{year}.npz'


def centers(year):
    filename(year)
    if PRIVATE.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External data required')
    return PRIVATE.parent/'limited_radio01'/year/'points.npz'


def training(year):
    for i,y in enumerate(train_fixes(year)):
        job=(year,'train',i)
        motion=load(motion_file(year,i))
        aux=load(target(job))
        aux['WIFI']=aux['WIFI'][:0]
        with np.load(source(job),allow_pickle=False) as f: acc=f['ACCE']
        r=build(motion['t'],acc,aux)
        z,ok,w,dt=targets(motion,y)
        yield z[ok],w[ok],dt[ok],motion['v'],ok,r


def fit(year):
    dst=filename(year)
    rows=list(training(year))
    if len(rows)!=N[year]:raise ValueError('Training coverage changed')
    x,cells,y,w,dt=features(rows,'combined')
    cols=np.ptp(x,axis=0)>1.e-7
    x=x[:,cols]
    clf=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
                             random_state=17113,n_jobs=1,class_weight='balanced')
    clf.fit(x,y,sample_weight=w)
    model=pack(clf)
    test=x[::max(1,len(x)//1000)]
    np.testing.assert_allclose(clf.predict_proba(test),infer(model,test),rtol=0.,atol=1.e-10)
    model['keep']=cols
    if dst.exists():
        weights=load(dst)
        for k,v in model.items():np.testing.assert_array_equal(weights[k],v)
    else:np.savez_compressed(dst,**model)
    save(centers(year),points=cells)
    return dict(records=len(rows),samples=len(y),within_two=int((dt<=2.).sum()),
        width=x.shape[1],cells=len(cells),bytes=dst.stat().st_size,hash=checksum(dst))


def lock():
    return {k:checksum(ROOT/k) for k in ('limited_radio/PLAN.md','limited_radio/learn.py',
          'walking_signal/train_lock.json','walking_signal/fit.py','signal_match/features.py',
          'signal_match/tree.py')}


if __name__=='__main__':
    verify(HERE/'training_lock.json',lock())
    report={}
    for y in SITES:
        report[y]=fit(y)
        print(y,report[y],flush=True)
    verify(HERE/'training.json',report)
