"""Use activity labels only for training or after prediction fingerprints are fixed."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lift_inertial import signals
from lift_inertial.signals import require, prior

HERE=Path(__file__).parent
NAME='landing-walk-4s-v1.json'
GAIT={'Walking','Running','Upstairs','Downstairs','RampUp','RampDown'}
REST={'ElevatorUp','ElevatorDown','Standing','Sitting','LyingDown'}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def design(row):
    n=max(0,(len(row)-16)//2+1)
    if not n:
        return np.empty((0,12))
    w=np.lib.stride_tricks.sliding_window_view(row,16,axis=0)[::2]
    median,spread,mean,sd=w.transpose(1,0,2)
    change=np.abs(np.diff(median,axis=1))
    # Offset-independent features over a trailing window, no pressure or heading.
    x=np.column_stack([np.std(median,axis=1),np.std(mean,axis=1),
        change.mean(axis=1),change.std(axis=1),spread.mean(axis=1),
        sd.mean(axis=1),sd.std(axis=1),np.min(sd,axis=1),
        np.min(spread,axis=1),np.mean(sd>.3,axis=1),
        np.mean(spread>.8,axis=1),np.mean(change>.4,axis=1)])
    x=np.log1p(np.clip(x,0,25))
    x[~np.isfinite(w).all(axis=(1,2))]=np.nan
    require(x.shape==(n,12),'Size')
    return x


def labels(part):
    return [(p,a.split('_')[0]) for p,a in signals.order(part)]


def train():
    raw,sha=signals.cache('train')
    group=labels('train')
    data=[]
    for r,(person,activity) in zip(raw,group,strict=True):
        require(activity in GAIT|REST,'Unknown activity')
        x=design(r)
        x=x[np.isfinite(x).all(axis=1)]
        if len(x):
            data.append((person,int(activity in GAIT),x))
    records=Counter((p,k) for p,k,x in data)
    people=Counter(k for p,k in records)
    weights=np.concatenate([np.full(len(x),len(data)/(2*people[k]*records[p,k]*len(x))) for p,k,x in data])
    x=np.vstack([x for p,k,x in data])
    y=np.concatenate([np.full(len(t),k) for p,k,t in data])
    require(np.allclose([weights[y==k].sum() for k in range(2)],len(data)/2),'Weights')
    scaler=StandardScaler().fit(x,sample_weight=weights)
    learner=LogisticRegression(C=1.,max_iter=1000,tol=1.e-8,solver='lbfgs')
    learner.fit(scaler.transform(x),y,sample_weight=weights)
    beta=learner.coef_[0]/scaler.scale_
    alpha=float(learner.intercept_[0]-scaler.mean_@beta)
    pred=1/(1+np.exp(-(x@beta+alpha)))
    np.testing.assert_allclose(learner.predict_proba(scaler.transform(x))[:,1],pred,atol=1.e-12)
    model=dict(version=1,intercept=alpha,weights=beta.tolist())
    encoded=(json.dumps(model,allow_nan=False,sort_keys=True)+'\n').encode()
    path=prior.CACHE/NAME
    require(path.parent.resolve().is_relative_to(prior.CACHE.resolve()) and not path.is_symlink() and
            not path.resolve().is_relative_to(HERE.resolve().parent),'Private cache path')
    if not path.exists():
        with path.open('xb') as f:
            f.write(encoded)
    require(path.read_bytes()==encoded,'Frozen weights changed')
    return model,dict(records=len(raw),participants=len(set(p for p,k in group)),usable=len(data),
        windows=len(x),train=sha,model=digest(encoded),numpy=np.__version__,sklearn=sklearn.__version__)


def predictions(rows,model):
    out=[]
    for row in rows:
        x=design(row)
        scores=1/(1+np.exp(-(x@np.array(model['weights'])+model['intercept'])))
        high=scores>=.8
        fire=np.zeros(len(high),bool)
        fire[2:]=high[:-2]&high[1:-1]&high[2:]
        out.append((np.isfinite(scores),fire))
    return out


def update(file,obj):
    path=HERE/file
    encoded=json.dumps(obj,indent=2,allow_nan=False)+'\n'
    if path.exists():
        require(path.read_text(encoding='utf8')==encoded,'Changed result '+file)
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(encoded)


def run():
    with threadpool_limits(limits=1):
        model,stats=train()
        print('Fit',stats['records'],stats['windows'],flush=True)
        raw,sha=signals.cache('validation')
        out=predictions(raw,model)
    h=hashlib.sha256()
    for valid,fire in out:
        h.update(len(valid).to_bytes(8,'little'))
        h.update(valid.tobytes())
        h.update(fire.tobytes())
    lock=dict(training=stats,validation=sha,decision=h.hexdigest(),
        sources={k:digest((HERE/k).read_bytes().replace(b'\r\n',b'\n')) for k in
                 ('locomotion.py','CONFLICT.md','../lift_inertial/signals.py','../carry_pressure/experiment.py')})
    update('walk-lock.json',lock)
    keys=labels('validation')
    group={}
    people={p for p,k in keys}
    require(len(people)==21 and people.isdisjoint(p for p,k in labels('train')),'Split leak')
    for (valid,fire),(who,activity) in zip(out,keys,strict=True):
        name='stairs' if activity in ('Upstairs','Downstairs') else (
             'lift' if activity.startswith('Elevator') else 'gait' if activity in GAIT else 'rest')
        group.setdefault(name,Counter()).update(records=1,windows=len(valid),usable=int(valid.sum()),
            detected=int(fire.any()),positive=int(fire.sum()))
    report=dict(subjects=len(people),records=len(keys),events=group,reusedDevelopment=True,fieldVerified=False)
    update('walk-dev.json',report)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    run()
