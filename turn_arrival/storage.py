"""Training and development scope and local-only model storage."""
import json
from pathlib import Path
import numpy as np
from tracking.source import LOCAL
from stride_field.records import ROOT,hashfile,train_fixes,pm,get,manifest,N
from correction_value.storage import inputs,base,MODES,verified,ctl
from .imu import describe

SITE='2022'
HERE=Path(__file__).resolve().parent
OUT=ROOT/'turn-arrival'
WEIGHTS=OUT/'event.joblib'


def read(name):
    return json.loads((OUT/(name+'.json')).read_text('utf8'))


def save(name,value):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False),'utf8')


def version(*modules):
    return {n:hashfile(HERE/(n+'.py')) for n in ('storage','imu',*modules)}


def features(job,t):
    yr,part,i=job
    if yr!=SITE or not (part=='train' and i in range(N[yr]) or job in pm.jobs()):
        raise ValueError('Unregistered walk')
    with np.load(LOCAL/yr/'features'/f'{part}-{i:03}.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['t'],t)
        return f['X'][:,:86],f['turn'],f['valid'].astype(bool)


def ref(y,t):
    k=np.flatnonzero(np.diff(y[:,3]))+1
    i=t.searchsorted(y[k,0],side='right')-1
    if (i<0).any() or (y[k,0]-t[i]>.501).any():
        raise ValueError('Unsynchronized measurements')
    return i,np.sign(y[k,3]-y[k-1,3]).astype(int)
