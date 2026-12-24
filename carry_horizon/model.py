"""Small causal correction calibrated on sums of predicted 0.5 s vectors."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np

from carry_cap.records import require
from carry_heading import model as prior, training as tr

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE/'weights.json'
DURATIONS = (10,20,30)


def source(names=''):
    core = ('__init__.py PLAN.md model.py ../carry_heading/weights.json ../carry_heading/model.py '
            '../carry_heading/training.py ../carry_cap/records.py ../carry_cap/study.py '
            '../stride_calibration/fit.py ../carry_distance/model.py ../carry_evidence/running.py '
            '../field_turn/inertial.py ../tracking/motion.py ../carry/fetch.py ../axis_carry/study.py ')
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for k in (core+names).split()}


def basis(v,axis,x):
    """Constrain the delta to be zero at rest and equivariant to a rotated world."""
    n = len(v)
    require(v.shape==axis.shape==(n,) and x.shape==(n,120) and n and
            all(np.isfinite(a).all() for a in (v,axis,x)) and
            np.allclose(abs(axis),1.) and abs(v).max()<=1.50000001,'Invalid kinematics')
    j = np.arange(n)
    speed = abs(v)*2
    pace = np.clip(speed-1.,-1,1)
    inc = np.clip(speed-speed[(j-1).clip(0)],-1,1)
    shake = np.clip(x[:,6],0,2)
    spin = np.clip(x[:,3],0,2)
    features = [np.ones(n),pace,inc,shake,spin]
    for lag in (1,2,4):
        change = axis*axis[(j-lag).clip(0)].conj()
        features.extend([1.-change.real,1j*change.imag])
    return v[:,None]*np.column_stack(features)


def inertial(acc,gyro,start,net):
    s = prior.sensors(acc,gyro,start)['half']
    pred = prior.infer(s,net)
    v = pred['corrected']
    return v,basis(v,pred['axis'],s['speed'][s['start']:])


def corrected(v,x,beta):
    require(v.ndim==1 and x.ndim==2 and len(x)==len(v) and
            len(beta) in (1,x.shape[1]) and np.isfinite(beta).all(),'Invalid weights')
    delta = x[:,:len(beta)]@beta
    z = v+delta*np.minimum(1.,.25*abs(v)/np.maximum(abs(delta),1.e-12))
    return z*np.minimum(1.,1.5/np.maximum(abs(z),1.e-12))


def intervals(valid,seconds,step):
    require(valid.dtype==bool and valid.ndim==1 and seconds in DURATIONS and
            step in (1,seconds),'Bad interval')
    width = 2*seconds
    first = np.arange(0,len(valid)-width+1,2*step)
    missed = np.r_[0,(~valid).cumsum()]
    ok = missed[first+width]==missed[first]
    return first[ok],first[ok]+width,int((~ok).sum())


def robust(x,y,people):
    """Complex residual, real coefficients, L2 prior around unchanged motion."""
    require(x.ndim==2 and y.shape==(len(x),) and len(y)==len(people)>0 and
            np.isfinite(x).all() and np.isfinite(y).all(),'Missing training data')
    mass = tr.equal_people(people)
    beta = np.zeros(x.shape[1])
    for _ in range(12):
        weight = mass/np.maximum(1.,abs(y-x@beta)/1.5)
        h = x.T.conj()*weight
        beta = np.linalg.solve((h@x).real+.5*np.eye(len(beta)),(h@y).real)
    return beta.tolist()


def fit():
    stamp = source()
    base = json.loads(tr.WEIGHTS.read_text('utf8'))
    require(base['source']==tr.source(),'Changed heading model')
    net = base['models']['half']
    split = tr.Split()
    blocks,people,counts = [],[],Counter()
    for w in tr.training():
        split.check(w,True)
        counts['walks']+=1
        first,head,truth = tr.reference(w)
        if first is None:
            continue
        counts['launched']+=1
        v,x = inertial(w.acc,w.gyro,first,net)
        d,ok = (a[2*first:] for a in truth['half'])
        require(len(v)>=len(d),'Truncated sensor data')
        error = np.where(ok,d*head.conjugate()-v[:len(d)],0j)
        z = np.c_[x[:len(d)],error]
        prefix = np.vstack([np.zeros(z.shape[1]),z.cumsum(0)])
        for h in DURATIONS:
            l,r,_ = intervals(ok,h,1)
            blocks.append(prefix[r]-prefix[l])
            people.extend([(w.dataset,w.person)]*len(l))
            counts[str(h)]+=len(l)
    require(counts['walks']==75 and counts['launched']==72 and len(split.people)==9 and
            len(set(people))==9,'Training scope')
    data = np.vstack(blocks)
    x,y = data[:,:-1],data[:,-1]
    weights = dict(source=stamp,counts=dict(counts),participants=len(set(people)),
                   scale=robust(x[:,:1],y,people),vector=robust(x,y,people))
    require(source()==stamp,'Training code changed')
    tr.freeze(WEIGHTS,weights)
    return split,base['models'],weights


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        print(fit()[-1]['counts'])
