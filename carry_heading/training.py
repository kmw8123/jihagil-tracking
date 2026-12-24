"""Fit both sensor clocks on the previously used WU/A split only."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.neural_network import MLPRegressor

from carry_cap.records import require
from carry_vector import experiment as cv
from stride_calibration.fit import training,Split,equal_people,fingerprint
from .model import sensors,pair_rows,regression,speed

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'weights.json'
CLOCKS = ('whole','half')


def hashes(names):
    return {key:sha256((HERE/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for key in names.split()}


def source():
    return hashes('PLAN.md model.py training.py ../carry_cap/records.py ../carry_cap/study.py '
                  '../stride_calibration/fit.py ../carry_vector/experiment.py ../carry_distance/model.py '
                  '../carry_evidence/manifest.json ../carry_evidence/results.json '
                  '../carry_evidence/running.py ../field_turn/inertial.py ../tracking/motion.py '
                  '../carry/fetch.py ../axis_carry/study.py')


def freeze(file,doc):
    if file.exists():
        require(json.loads(file.read_text('utf8'))==doc,'Changed numerical result')
    else:
        with file.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,allow_nan=False,separators=(',',':'))
            f.write('\n')


def reference(w):
    """Use launch time as an explicit initial condition, never as a numeric feature."""
    xy,ok,_ = w.grid()
    z = xy[:,0]+1j*xy[:,1]
    n = len(ok)//2
    whole = ok[:2*n].reshape(-1,2).all(1)
    d = np.diff(z[::2])
    launch = np.flatnonzero(whole & (abs(d)>=.5) & (np.arange(n)>=1))
    first = int(launch[0])+1 if len(launch) else None
    direction = d[first-1]/abs(d[first-1]) if first else None
    return first,direction,dict(whole=(d,whole),half=(np.diff(z),ok))


def distance(x,y,mass):
    """Small exported speed MLP with person-balanced sampling."""
    require(x.shape==(len(y),120) and len(y)==len(mass) and np.isfinite(x).all()
            and np.isfinite(y).all() and (y>=0).all(),'Invalid speed data')
    mass = mass/mass.sum()
    mean = mass@x
    scale = np.sqrt(mass@((x-mean)**2)).clip(.001)
    z = ((x-mean)/scale).clip(-6.,6.)
    rng = np.random.default_rng(2705)
    mlp = MLPRegressor(hidden_layer_sizes=(16,),activation='tanh',solver='adam',
                       batch_size=128,random_state=2705,shuffle=False)
    for _ in range(30):
        j = rng.choice(len(x),len(x),replace=True,p=mass)
        mlp.partial_fit(z[j],y[j])
    out = dict(mean=mean.tolist(),scale=scale.tolist(),w=mlp.coefs_[0].tolist(),
               b=mlp.intercepts_[0].tolist(),v=mlp.coefs_[1].ravel().tolist(),
               c=float(mlp.intercepts_[1][0]))
    np.testing.assert_allclose(speed(x,out),mlp.predict(z).clip(0.,3.),atol=1.e-9,rtol=0.)
    return out


def calibration(data):
    x,y,p,d,e = zip(*data)
    xx,yy,dd,ee = np.vstack(x),np.concatenate(y),np.vstack(d),np.concatenate(e)
    people = [k for k,v in zip(p,y) for _ in range(len(v))]
    angle_people = [k for k,v in zip(p,e) for _ in range(len(v))]
    require(len(set(people))==len(set(angle_people))==9,'Missing training participant')
    return dict(distance=distance(xx,yy,equal_people(people)),direction=regression(dd,ee,equal_people(angle_people)),
                speed_n=len(yy),angle_pairs=len(ee))


def fit():
    before = source()
    split = Split()
    rows = {k:[] for k in CLOCKS}
    counts = Counter()
    prior = []
    for w in training():
        split.check(w,True)
        key = w.dataset,w.person
        counts[w.dataset+'_records'] += 1
        first,direction,truth = reference(w)
        # Sessions without launch can still train the speed net, never the direction net.
        obs = sensors(w.acc,w.gyro,first or 2)
        counts['known_launch'] += int(first is not None)
        for name,s in obs.items():
            d,ok = truth[name]
            n = len(d)
            require(len(s['axis'])>=n,'Training clock mismatch')
            start = s['start'] if first else n
            f,b = pair_rows(s['axis'][:n],s['features'][:n],d,ok,s['hz'],start)
            choose = ok & (np.arange(n)>=s['hz']-1)
            rows[name].append((s['speed'][:n][choose],s['hz']*abs(d[choose]),key,f,b))
        if w.dataset=='Tyrex':
            s = obs['whole']
            require(first is not None,'No training launch')
            old_axis,local = cv.relative(cv.project(w.acc,w.gyro,len(s['axis'])),first-1)
            np.testing.assert_allclose(s['axis'],old_axis,atol=1.e-9,rtol=0.)
            prior.append(dict(start=first,end=len(truth['whole'][0]),x=s['speed'],
                              features=np.c_[s['speed'],local].astype('f4'),pos=w.xy,valid=w.valid,
                              heading=direction,angle=s['axis']))
    require(counts['WU_records']==73 and counts['Tyrex_records']==2 and len(split.people)==9,
            'Training split changed')
    # Same training data and scalar speed arm. The vector arm is not used.
    old = cv.train(prior)
    require(old['count']==222,'Changed prior training')
    doc = dict(source=before,counts=dict(counts),people=len(split.people),
               baseline=fingerprint(old['distance']),sklearn=sklearn.__version__,numpy=np.__version__,
               models={k:calibration(v) for k,v in rows.items()})
    require(before==source(),'Training source changed')
    freeze(WEIGHTS,doc)
    return split,old['distance'],doc


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        _,_,result = fit()
        print(result['counts'],{k:(v['speed_n'],v['angle_pairs']) for k,v in result['models'].items()})
