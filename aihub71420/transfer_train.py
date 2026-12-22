"""Controlled detector training for real walking. Development evaluation is separate."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .transfer_data import gather,training_pairs,atlas_for
from .importer import ROOT
from passage_match.train import YEARS


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def fit():
    # Only transfer the fitted score function, never the Seoul radio map or device registry.
    src=ROOT/'eulji_sample-day.joblib'
    metadata=json.loads((ROOT/'eulji_sample-day.json').read_text('utf8'))
    if hashfile(src)!=metadata['weights_sha256'] or metadata['schema']['site']!='eulji_sample':
        raise ValueError('Sample changed')
    seed=joblib.load(src)['model']
    study={'source_sha256':metadata['weights_sha256'],'training':{}}
    X=[]; Y=[]
    for year in YEARS:
        rows,marks=gather(year)
        a=atlas_for(rows,np.arange(len(rows)))
        path=ROOT/f'walking-{year}.joblib'
        joblib.dump(a[:2],path,compress=3)
        xs,ys=zip(*training_pairs(rows,marks))
        X.append(np.vstack(xs))
        Y.append(np.concatenate(ys))
        study['training'][year]=dict(records=len(rows),reference_scans=a[2],
                reference_points=len(a[1]['xy']),radio_slots=len(a[0]),
                cross_fitted_pairs=len(Y[-1]),atlas_sha256=hashfile(path))
        print(year,study['training'][year],flush=True)
    x,y=np.vstack(X),np.concatenate(Y)
    ai=seed.predict(x)
    models={'eulji':seed}
    for name,matrix in [('local',x),('augmented',np.column_stack((x,ai)))]:
        m=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,min_samples_leaf=32,
                l2_regularization=3.,learning_rate=.09,early_stopping=False,random_state=71420)
        m.fit(matrix,y)
        models[name]=m
    path=ROOT/'walking-detectors.joblib'
    joblib.dump(models,path,compress=3)
    study['detectors_sha256']=hashfile(path)
    (ROOT/'walking-fit.json').write_text(json.dumps(study,indent=2),'utf8')
    print('trained',len(x),study['detectors_sha256'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit()
