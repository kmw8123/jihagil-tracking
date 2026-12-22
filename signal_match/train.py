"""Train on public survey labels, independent of any validation labels."""
import json
import sklearn
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from tracking.train import xy
from heading_drift.train import geo
from heading_drift.run import checksum,verify
from .extract import LOCAL,HERE,ROOT,YEARS,target,ipin2018
from .features import build
from .tree import pack,infer,DEPTH

N = dict(zip(YEARS,(22,50,78,89,72)))
VAL = dict(zip(YEARS,(15,9,13,24,2)))
MODES = ('field','combined')


def source(job):
    target(job)
    yr,part,i = job
    return (ipin2018.SITE if yr=='2018' else LOCAL/yr)/part/f'{part}-{i:03}.npz'


def train_fixes(year):
    for i in range(N[year]):
        with np.load(source((year,'train',i)),allow_pickle=False) as a:
            yield a['POSI']


def catalogue(year):
    g,_ = geo(year)
    z = np.vstack(list(train_fixes(year)))
    return np.unique(np.c_[xy(z,g['origin']),z[:,3]],axis=0)


def observations(job,t):
    with np.load(source(job),allow_pickle=False) as a, np.load(target(job),allow_pickle=False) as b:
        return build(t,a['ACCE'],b)


def dataset(year):
    g,_ = geo(year)
    points = catalogue(year)
    codes = {tuple(p):i for i,p in enumerate(points)}
    data = {k:[] for k in MODES}
    for i,y in enumerate(train_fixes(year)):
        t = y[0,0]+.5*np.arange(1,1+int(2*(y[-1,0]-y[0,0])))
        if not len(t):continue
        j = y[:,0].searchsorted(t).clip(1,len(y)-1)
        j -= (abs(t-y[j-1,0]) < abs(t-y[j,0])).astype(int)
        keep = abs(t-y[j,0])<=2.
        ref = np.array([codes[tuple(q)] for q in np.c_[xy(y,g['origin']),y[:,3]]])
        for k,(x,ok) in observations((year,'train',i),t).items():
            pick = keep & ok
            if pick.any():data[k].append((x[pick],ref[j[pick]]))
    return data,points


def file(year,k):
    if year not in YEARS or k not in MODES:raise ValueError(year)
    return HERE/f'ipin{year}_{k}.npz'


def fit(d,path):
    x = np.vstack([a for a,b in d])
    y = np.concatenate([b for a,b in d])
    keep = np.ptp(x,axis=0)>1.e-7
    x = x[:,keep]
    m = ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=3,
                             random_state=31187,n_jobs=1,class_weight='balanced')
    m.fit(x,y)
    w = pack(m)
    gap = np.max(np.abs(m.predict_proba(x)-infer(w,x)))
    if gap>1.e-10:raise ValueError('Inconsistent numerical model')
    w.update(classes=m.classes_,keep=keep)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            for k,v in w.items():np.testing.assert_array_equal(f[k],v)
    else:np.savez_compressed(path,**w)
    return dict(sessions=len(d),points=len(m.classes_),frames=len(y),width=x.shape[1],
                max_export_delta=float(gap),sha256=checksum(path))


def lock():
    return {k:checksum(HERE/k) for k in ('train.py','tree.py','features.py','extract.py','PLAN.md')}


if __name__=='__main__':
    verify(HERE/'training_lock.json',lock())
    stats = {}
    for year in YEARS:
        data,points = dataset(year)
        stats[year] = {k:fit(data[k],file(year,k)) for k in MODES}
        stats[year]['survey_points'] = len(points)
        print(year,[(k,q['frames']) for k,q in stats[year].items() if k in MODES],flush=True)
    verify(HERE/'training.json',dict(models=stats,sklearn=sklearn.__version__,numpy=np.__version__))
