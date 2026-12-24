"""Local training only. Frozen distance calibration sees accelerometer and gyro features."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from carry_cap.records import Walk,require
from carry_cap.study import Unique,WEIGHTS
from tracking.motion import encode,predict
from tracking.attitude import propagate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ('ipin','gain','wu_only','joint')
LIMIT = 1.5
SEED = 2412


def training():
    """Only the 73 WU training walks used by carry_field and Tyrex participant A."""
    from carry import fetch as wu
    import pandas as pd
    from axis_carry.study import local_only,ref
    from scipy.io import loadmat
    require(wu.ARCHIVE.stat().st_size==wu.SIZE,'Unexpected WU archive')
    fields = ['timestamp',*wu.SENSORS,'x_head1','y_head1']
    with ZipFile(wu.ARCHIVE) as z:
        for _,key in wu.select(z,'train'):
            _,person,place,pace,*_ = key.split('/')
            if place not in ('hand_hold','trouser_pocket','back_pocket','breast_pocket'):
                continue
            require(int(person[7:]) in range(1,9) and pace in ('slow','normal','fast'),
                    'Unexpected WU training condition')
            with z.open(key) as f:
                data = pd.read_csv(f,usecols=fields,engine='c')[fields].to_numpy(float)
            t = (data[:,0]-data[0,0])/1000.
            mode = ('hand_' if place=='hand_hold' else 'pocket_')+pace
            yield Walk('WU',mode,person,t,data[:,7:9],np.ones(len(t),bool),
                       np.c_[t,data[:,1:4]],np.c_[t,data[:,4:7]])
    old = json.loads((ref.HERE/'results.json').read_text('utf8'))['quality']
    for i,mode in ((0,'pocket'),(1,'hand')):
        path,af,gf,sf = [local_only(i,k) for k in ref.FILES]
        doc = loadmat(path,simplify_cells=True)
        meta, = (v for k,v in doc.items() if not k.startswith('_'))
        body = meta['RigidBodies']
        pos,rot = body['Positions'].T/1000.,body['Rotations'].T
        valid = np.isfinite(pos).all(1) & np.isfinite(rot).all(1)
        jump = np.linalg.norm(np.diff(pos,axis=0),axis=1)>.20
        valid[1:] &= ~jump
        valid[:-1] &= ~jump
        expected = old['A_'+mode]
        acc,gyro = np.loadtxt(af),np.loadtxt(gf)
        offset = float(np.loadtxt(sf))
        require(meta['FrameRate']==60 and len(pos)==expected['frames']
                and int(valid.sum())==expected['frames_used'] and expected['marked_bad']==0
                and ref.sync(rot,valid,gyro,offset)==expected['sync'] and expected['sync']['usable'],
                'Tyrex training quality changed')
        acc[:,0] += offset
        gyro[:,0] += offset
        yield Walk('Tyrex',mode+'_running',1,np.arange(len(pos))/60.,pos[:,:2],valid,acc,gyro)


class Split:
    """Private IDs and sensor digests live only for this invocation."""
    def __init__(self):
        self.unique = Unique()
        self.people = set()
        self.blocks = set()

    def check(self,w,train):
        key = (w.dataset,w.person)
        self.unique.add(w)
        n = min(len(w.acc),len(w.gyro))
        blocks = set()
        for i in range(0,n-799,800):
            sample = np.c_[w.acc[i:i+800,1:],w.gyro[i:i+800,1:]]
            blocks.add(sha256(sample.astype('<f4').tobytes()).digest())
        if train:
            self.people.add(key)
            self.blocks.update(blocks)
        else:
            require(key not in self.people and self.blocks.isdisjoint(blocks),
                    'Repeated training participant or inertial block')


def weights():
    expected = json.loads((ROOT/'run_motion/lock.json').read_text('utf8'))
    require(sha256(WEIGHTS.read_bytes()).hexdigest()==expected['../models/ipin2025/speed.npz'],
            'Changed IPIN speed weights')
    with np.load(WEIGHTS,allow_pickle=False) as model:
        return dict(model)


def features(acc,gyro,frozen):
    """No mode, label, station, person, path or optical input."""
    for x in (acc,gyro):
        require(x.ndim==2 and x.shape[1]==4 and np.isfinite(x).all() and
                (np.diff(x[:,0])>=0).all(),'Invalid sensor stream')
    raw = dict(ACCE=acc,GYRO=gyro,PRES=np.empty((0,2)))
    obs = encode(raw,0.)
    d = .5*predict(obs,frozen)
    turn = propagate(raw,0.,obs['t'])
    direction = np.exp(1j*(turn.cumsum()-.5*turn))
    x = np.column_stack([obs['X'][:,:86],d])
    require(np.isfinite(x).all() and np.isfinite(direction).all(),'Invalid motion features')
    return x,direction,obs['valid']


def equal_people(labels):
    counts = Counter(labels)
    return np.asarray([1./counts[k] for k in labels])/len(counts)


def train_model(x,y,people):
    require(x.shape==(len(y),87) and len(y)==len(people) and len(y)>0 and
            np.isfinite(x).all() and np.isfinite(y).all() and (y>=0.).all(),'Bad training data')
    wu = np.asarray([ds=='WU' for ds,_ in people])
    require(wu.any() and (~wu).any(),'Need WU and Tyrex')
    mass = equal_people(people)
    denom = mass@(x[:,-1]**2)
    require(denom>0.,'No measured motion')
    out = dict(gain=float((mass@(y*x[:,-1]))/denom))
    for name,mask in (('wu_only',wu),('joint',np.ones(len(wu),bool))):
        net = ExtraTreesRegressor(n_estimators=96,max_depth=14,max_features=.5,
                                  min_samples_leaf=8,random_state=SEED,n_jobs=1)
        out[name] = net.fit(x[mask],y[mask],sample_weight=mass[mask]/mass[mask].mean())
    return out


def fingerprint(net):
    h = sha256()
    for estimator in net.estimators_:
        tree = estimator.tree_
        for data in [tree.children_left,tree.children_right,tree.feature,tree.threshold,tree.value]:
            h.update(data.astype('<f8' if data.dtype.kind=='f' else '<i8').tobytes())
    return h.hexdigest()


def fit(frozen,split):
    x,y,people = [],[],[]
    counts = Counter()
    for w in training():
        split.check(w,True)
        f,_,imu = features(w.acc,w.gyro,frozen)
        xy,ok,_ = w.grid()
        require(len(imu)>=len(ok) and imu[:len(ok)].all(),'Missing training IMU')
        counts[w.dataset+'_records'] += 1
        counts[w.dataset+'_ticks'] += len(ok)
        counts[w.dataset+'_valid'] += int(ok.sum())
        x.append(f[:len(ok)][ok])
        y.append(np.linalg.norm(np.diff(xy,axis=0),axis=1)[ok])
        people.extend([(w.dataset,w.person)]*int(ok.sum()))
    require(counts['WU_records']==73 and counts['WU_ticks']==16679 and
            counts['Tyrex_records']==2 and len(set(people))==9,'Unexpected training split')
    net = train_model(np.vstack(x),np.concatenate(y),people)
    info = dict(counts=counts,people=len(set(people)),gain=round(net['gain'],9),
                fingerprints={k:fingerprint(net[k]) for k in ('wu_only','joint')})
    return net,info


def forecasts(acc,gyro,frozen,net):
    x,axis,valid = features(acc,gyro,frozen)
    out = dict(ipin=x[:,-1],gain=x[:,-1]*net['gain'])
    for name in ('wu_only','joint'):
        out[name] = net[name].predict(x)
    return {k:d.clip(0.,LIMIT) for k,d in out.items()},axis,valid
