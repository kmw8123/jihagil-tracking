"""Development-only raw channel replay, no radio or magnetometer trajectories."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json,hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.source import LOCAL,ROOT,sha
from tracking.motion import encode
from tracking.evaluate import baselines
from multifloor_heading.track import channels
from heading_drift.train import geo
from heading_drift.run import xy_options
from heading_drift.arbiter import infer,feats,fuse
from heading_drift.stable import stable
from heading_drift.model import variants
from floorflow.v3 import infer as level
from corridor_axis.map import atlas
from corridor_axis.soft import locate

HERE=Path(__file__).resolve().parent
N={'2018':15,'2019':9,'2020':13,'2022':24,'2025':2}
MODES={'default':(False,False),'gps':(True,False),
       'rotation':(False,True),'both':(True,True)}
CHANNELS=('ACCE','GYRO','PRES','GNSS','AHRS')
OUT=Path(os.environ.get('LOCALAPPDATA',Path.home()/'.cache'))/'Jihagil'/'recorder-channels02'


def source(year,i):
    if year not in N or type(i)!=int or i not in range(N[year]):
        raise ValueError('Development only')
    data=LOCAL/'heldout_sources'/year if year=='2018' else LOCAL/year
    return data/'validation'/f'validation-{i:03}.npz'


def record(year,i):
    file=source(year,i)
    with np.load(file,allow_pickle=False) as f:
        start=f['POSI'][0].copy()
        data={k:f[k] for k in CHANNELS[:-1]}
        if year=='2018':
            data['AHRS']=f['AHRS']
        else:
            with np.load(LOCAL/year/'ahrs'/file.name,allow_pickle=False) as g:
                data['AHRS']=g['a']
    return start,data


def sensors(data,gps,rotation):
    if set(data)!=set(CHANNELS):
        raise ValueError('Only recorder inputs allowed')
    raw={k:data[k] for k in CHANNELS[:3]}
    raw['GNSS']=data['GNSS'] if gps else np.empty((0,4))
    return raw,data['AHRS'] if rotation else np.empty((0,4))


@lru_cache(None)
def weights():
    with np.load(ROOT/'heading_drift'/'rank.npz',allow_pickle=False) as h:
        return dict(h)


def trace(year,s,raw,a):
    if s.shape!=(4,) or set(raw)!=set(CHANNELS[:-1]):
        raise ValueError('Bad departure or sensor data')
    g,links=geo(year)
    o=encode(raw,s[0])
    d=channels(raw,o,s,g,a)
    if year!='2018':
        d['floor']=level(raw,o,s,g,a)
    alt=variants(o,d,a)[0]['direct']
    def path(state):
        return locate(state,g,links,s[3],atlas=atlas(year),**xy_options())[0]
    p=path(d)
    if len(a):
        q=path(alt)
        target=fuse(p,q,infer(feats(p,q,d,alt,g),weights()))
    else:
        # Both particle passes are identical when no absolute direction exists.
        np.testing.assert_array_equal(alt['gyro'],d['gyro'])
        if np.any(alt['az']!=0):
            raise ValueError('Unexpected absolute direction')
        target=p
    v=.5*alt['old']*alt['gyro']*np.exp(1j*np.angle(alt['az']))
    original=stable(target,d['t'],s[0],d['ref'],v)
    # Without a global yaw, a zero phase does not mean walking east.
    # Use the particle centre and cap speed, omitting a fictitious heading.
    safe=stable(target,d['t'],s[0],d['ref']) if not len(a) else original
    return o,d,original,safe


def run(year,s,data,check=False):
    ref=None
    views={}
    stats={'pressure':0,'ahrs_ticks':0,'gps_ticks':0,'usable':0,'checks':0}
    for name,(gps,rotation) in MODES.items():
        raw,a=sensors(data,gps,rotation)
        o,d,p,safe=trace(year,s,raw,a)
        if ref is None:
            ref=d
        for k in ('floor','t','turn','old','valid'):
            np.testing.assert_array_equal(ref[k],d[k])
        if not gps and np.isfinite(d['gps']).all(1).any():
            raise ValueError('Location leaked through mask')
        if not rotation and abs(d['az']).any():
            raise ValueError('Rotation leaked through mask')
        views[name]=p
        views[name+'_safe']=safe
        if name=='both':
            views.update(baselines(raw,s,o,geo(year)[0]))
            stats.update(pressure=int(np.isfinite(o['p'][0])),usable=int(o['valid'].sum()),
                         ahrs_ticks=int((abs(d['az'])>.002).sum()),
                         gps_ticks=int((np.isfinite(d['gps']).all(1)&(d['gps'][:,2]<=50.)).sum()))
        if check:
            n=min(len(d['t'])//2,120)
            end=d['t'][n-1]+.24
            cut={k:v[v[:,0]<=end] for k,v in raw.items()}
            _,part,b,c=trace(year,s,cut,a[a[:,0]<=end])
            if len(part['t'])!=n:
                raise ValueError('Prefix length mismatch')
            for full,short in ((p,b),(safe,c)):
                np.testing.assert_allclose(full[:n],short,rtol=0.,atol=1.e-6,equal_nan=True)
            stats['checks']+=1
    return ref['t'],views,stats


def file(year,i):
    source(year,i)
    return OUT/f'{year}-{i}.npz'


def content_hash(path):
    if path.suffix in ('.py','.md','.json'):
        return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    return sha(path)


def signature():
    paths=('recorder_channels/replay.py','recorder_channels/PLAN.md','tracking/motion.py',
           'tracking/attitude.py','tracking/filter.py','tracking/evaluate.py','tracking/train.py',
           'corridor_axis/map.py','corridor_axis/soft.py','paired/landings.py','recovery/guard.py',
           'recovery/refresh.py','floor_integral/transfer.py','multifloor_heading/track.py',
           'compass/features.py','heading_drift/arbiter.py','heading_drift/stable.py',
           'heading_drift/model.py','heading_drift/train.py','floorflow/v3.py','floorflow/model.py',
           'floorflow/teacher_v3.json','floorflow/decision_v3.json','floorflow/trees.json',
           'floors/linear_2022.json','models/ipin2025/speed.npz','heading_drift/rank.npz',
           'paired/validation_xy.json','compass/velocity.npz')
    return {k:content_hash(ROOT/k) for k in paths}


def worker(item):
    year,i=item
    with threadpool_limits(limits=1):
        s,data=record(year,i)
        t,views,count=run(year,s,data,i==0)
        dest=file(year,i)
        np.savez(dest,**views,t=t,**count)
        return dest.name,sha(dest),len(t),count['checks']


def main():
    if LOCAL.resolve().is_relative_to(ROOT) or OUT.resolve().is_relative_to(ROOT):
        raise ValueError('Private cache outside the repository required')
    src=signature()
    OUT.mkdir(parents=True,exist_ok=True)
    log=dict(source=src,files={},ticks=0,checks=0)
    items=[(y,i) for y,n in N.items() for i in range(n)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,digest,n,checks in pool.map(worker,items):
            log['ticks']+=n
            log['checks']+=checks
            log['files'][name]=digest
            if len(log['files'])%8==0:
                print('walks',len(log['files']),log['ticks'],flush=True)
    if (len(log['files'])!=63 or log['ticks']!=56533 or log['checks']!=20 or signature()!=src):
        raise ValueError('Changed source or coverage')
    (OUT/'manifest.json').write_text(json.dumps(log,allow_nan=False),'utf8')
    print('Verified',log['ticks'],log['checks'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
