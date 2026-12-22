"""Cache time-aligned inertial data and deidentified receiver events. No validation markers."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.train import xy
from slot_signal import extract
from signal_match import extract as aux
from radio_budget.run import mask
from wall_field import control as c
from stride_field.records import get,manifest,train_fixes,N,YEARS,pm,hashfile,ROOT

HERE=Path(__file__).resolve().parent
OUT=ROOT/'signal-sequence'


def read(key):
    return json.loads((OUT/(key+'.json')).read_text('utf8'))


def dump(key,value):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/(key+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False),'utf8')


def version():
    return dict(control=c.source(),prepare=hashfile(HERE/'prepare.py'),
                packets=hashfile(Path(extract.__file__)),observations=hashfile(Path(aux.__file__)))


def path(job):
    yr,part,i=job
    if yr not in YEARS or not (part=='train' and i in range(N[yr]) or job in pm.jobs()):
        raise ValueError('Training and development only')
    return OUT/f'{yr}-{part}-{i}.npz'


def ready():
    a=read('prepared')
    if a['source']!=version() or len(a['files'])!=374:
        raise ValueError('Stale signal data')
    return a['files']


def load(job,files):
    return c.verified(path(job),files)


def train(year,files):
    return [load((year,'train',i),files) for i in range(N[year])]


def base(job,d,ctrl):
    w=c.inputs(job,ctrl['files'])
    np.testing.assert_array_equal(d['t'],w['t'])
    np.testing.assert_array_equal(d['origin'],w['origin'])
    radio=pm.load(extract.file(job))
    if (np.diff(radio['time'])<0).any() or not all(np.isfinite(x).all() for x in radio.values()):
        raise ValueError('Irregular radio clock')
    return dict(t=d['t'],mag=d['mag'],valid=d['valid'],v=w['v'],**radio)


def record(job,w,files):
    path0=path(job)
    np.savez(path0,**w)
    files[path0.name]=hashfile(path0)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    src=version()
    sig=manifest()
    ctrl=c.load('control')
    if ctrl['source']!=src['control']:
        raise ValueError('Baseline changed')
    files={}
    for yr in YEARS:
        for i,y in enumerate(train_fixes(yr)):
            job=yr,'train',i
            d=get(job,sig)
            w=base(job,d,ctrl)
            a=xy(y,d['origin'])
            w.update(f=d['prior'][:,2],mark=y,z=a[:,0]+1j*a[:,1])
            record(job,w,files)
        print('training',yr,N[yr],flush=True)
    for job in pm.jobs():
        d=get(job,sig)
        w=base(job,d,ctrl)
        raw={k:w[k] for k in ('time','source','kind','db','age')}
        with np.load(pm.cache(job,'full'),allow_pickle=False) as q:
            start=q['start'][0]
        with np.load(aux.target(job),allow_pickle=False) as q:
            observed={k:q[k] for k in ('WIFI','BLE4')}
        _,sparse=mask(observed,raw,start,'sparse')
        w['selected']=(raw['kind']==0)&np.isin(raw['time'],sparse['time'])
        for key in raw:
            np.testing.assert_array_equal(raw[key][w['selected']],sparse[key])
        if np.any(np.diff(np.unique(sparse['time']))<30.-1.e-7):
            raise ValueError('Sparse wireless constraint')
        record(job,w,files)
    if len(files)!=374 or version()!=src:
        raise ValueError('Invalid inputs')
    dump('prepared',dict(source=src,files=files))
    print('sealed source cache',len(files))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
