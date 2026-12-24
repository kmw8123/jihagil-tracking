"""Allow-listed, local-only optical and inertial channels. No archive extraction."""
from dataclasses import dataclass
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(repr=False)
class Walk:
    dataset: str
    mode: str
    person: object
    t: np.ndarray
    xy: np.ndarray
    valid: np.ndarray
    acc: np.ndarray
    gyro: np.ndarray

    def grid(self,phase=0.):
        """Last eligible fix on each tick. No interpolation across missing labels."""
        t = self.t
        require(phase in (0.,.25) and t[0]==0 and np.isfinite(t).all() and
                (np.diff(t)>=0).all() and self.xy.shape==(len(t),2)
                and self.valid.shape==t.shape,'Invalid optical data')
        ticks = phase+.5*np.arange(int((t[-1]-phase)*2)+1)
        good = self.valid & np.isfinite(self.xy).all(1)
        known = np.flatnonzero(good)
        require(len(known)>0 and len(ticks)>1,'Missing optical data')
        j = t[known].searchsorted(ticks,side='right')-1
        index = known[j.clip(min=0)]
        ttl = .0200001 if self.dataset=='WU' else 1.e-8
        ok = (j>=0) & (ticks-t[index]<=ttl)
        xy = np.where(ok[:,None],self.xy[index],np.nan)
        eligible = ok[:-1] & ok[1:]
        if self.dataset=='Tyrex':
            # Require every 60 Hz optical frame in the interval, including both ends.
            bad = np.r_[0,(~good).cumsum()]
            eligible &= bad[index[1:]+1]==bad[index[:-1]]
        jump = np.linalg.norm(np.diff(self.xy[known],axis=0),axis=1)
        flags = np.r_[0,(jump>(.20 if self.dataset=='Tyrex' else .10)).cumsum()]
        return xy,eligible,np.diff(flags[j.clip(min=0)])>0


def oxford():
    from axis_carry import study as prior
    cache = prior.OxfordCache()
    try:
        for name,mode in (("handheld","hand_walking"),("pocket","pocket_walking"),
                          ("running","hand_running")):
            for imu,vi in prior.permitted(cache,name):
                x = np.loadtxt(BytesIO(cache.read(imu)),delimiter=",")
                xy = np.loadtxt(BytesIO(cache.read(vi)),delimiter=",",usecols=(2,3))
                require(x.shape==(len(xy),16) and np.isfinite(xy).all(),'Unexpected Oxford data')
                t = np.arange(len(x))/100.
                yield Walk('OxIOD',mode,0,t,xy,np.ones(len(x),bool),
                           np.c_[t,-9.80665*(x[:,7:10]+x[:,10:13])],np.c_[t,x[:,4:7]])
    finally:
        cache.zip.close()


def wu_validation():
    import pandas as pd
    from carry import fetch as wu
    require(wu.ARCHIVE.stat().st_size==wu.SIZE,'WU archive changed')
    fields = ['timestamp',*wu.SENSORS,'x_head1','y_head1']
    with ZipFile(wu.ARCHIVE) as z:
        for _,key in wu.select(z,'val'):
            _,person,place,pace,*_ = key.split('/')
            if place not in ('hand_hold','trouser_pocket','back_pocket','breast_pocket'):
                continue
            require(int(person[7:]) in (9,10) and pace in ('slow','normal','fast'),
                    'Unexpected WU selection')
            with z.open(key) as f:
                data = pd.read_csv(f,usecols=fields,engine='c')[fields].to_numpy(float)
            t = (data[:,0]-data[0,0])/1000.
            mode = ('hand_' if place=='hand_hold' else 'pocket_')+pace
            yield Walk('WU',mode,person,t,data[:,7:9],np.ones(len(t),bool),
                       np.c_[t,data[:,1:4]],np.c_[t,data[:,4:7]])


def tyrex_validation():
    from axis_carry.study import local_only,ref
    from scipy.io import loadmat
    old = json.loads((ref.HERE/'results.json').read_text('utf8'))['quality']
    for i,mode in ((2,'pocket'),(3,'hand')):
        path,accfile,gyrofile,shift = [local_only(i,key) for key in ref.FILES]
        doc = loadmat(path,simplify_cells=True)
        meta, = (v for k,v in doc.items() if not k.startswith('_'))
        body = meta['RigidBodies']
        xyz,rot = body['Positions'].T/1000.,body['Rotations'].T
        expected = old['B_'+mode]
        require(meta['FrameRate']==60 and len(xyz)==expected['frames'],'Tyrex reference mismatch')
        t = np.arange(len(xyz))/60.
        ok = np.isfinite(xyz).all(1) & np.isfinite(rot).all(1)
        if mode=='hand':
            ok &= (t<36.) | (t>47.5)
        jumps = np.linalg.norm(np.diff(xyz,axis=0),axis=1)>.20
        ok[:-1] &= ~jumps
        ok[1:] &= ~jumps
        acc,gyro = np.loadtxt(accfile),np.loadtxt(gyrofile)
        offset = float(np.loadtxt(shift))
        require(int(ok.sum())==expected['frames_used'] and
                ref.sync(rot,ok,gyro,offset)==expected['sync'] and expected['sync']['usable'],
                'Tyrex mask or alignment changed')
        for stream in (acc,gyro):
            stream[:,0] += offset
        yield Walk('Tyrex',mode+'_running',0,t,xyz[:,:2],ok,acc,gyro)


def walks():
    yield from oxford()
    yield from wu_validation()
    yield from tyrex_validation()
