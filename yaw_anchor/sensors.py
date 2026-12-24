"""Rebuild the masked inputs before training. Only the query's start and sensor clock survive."""
from collections import Counter
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from tracking import attitude,motion
from tracking.train import xy
from vertical_stride.guard import apply_guard
from vertical_stride.stream import load_config
from floorflow.v3 import infer
from floor_integral.run import speed
from recovery.refresh import deduplicate
from heading_drift.train import geo
from attitude_gap.data import paths,jobs,digest as absorb
from signal_sequence import prepare as p
from . import SITES,check,digest,LOCAL,HERE,stamp,read,save


def version():
    return stamp('PLAN.md __init__.py sensors.py ../attitude_gap/data.py ../tracking/motion.py '
       '../tracking/train.py ../tracking/attitude.py ../recovery/refresh.py ../recovery/guard.py '
       '../heading_drift/train.py ../multifloor_heading/track.py ../vertical_stride/guard.py '
       '../vertical_stride/model.py ../vertical_stride/stream.py ../vertical_stride/training.json '
       '../vertical_stride/guard.json ../floor_integral/run.py ../floorflow/v3.py ../floorflow/model.py '
       '../floors/model.py ../floorflow/teacher_v3.json ../floorflow/decision_v3.json '
       '../floors/linear_2022.json ../signal_sequence/prepare.py ../models/ipin2025/speed.npz')


def file(job):
    paths(job)
    s,part,i=job
    return LOCAL/f'{s}-{part}-{i}.npz'


def encode(r,start,g,n,config):
    check(set(r)=={'ACCE','GYRO','PRES','GNSS'},'Only allowed sensors')
    t0=start[0]
    obs=motion.encode(dict(ACCE=r['ACCE'],GYRO=r['GYRO'],PRES=r['PRES'],
                            clock=np.array([[t0+n*.5+.001]])),t0)
    t=obs['t']
    check(len(t)==n,'Schedule')
    turn=attitude.propagate(r,t0,t)
    direction=np.exp(1j*(np.cumsum(turn)-.5*turn))
    rel=.5*motion.predict(obs,speed())*direction
    v=apply_guard(obs,rel,*config)
    floor=infer({},obs,start,g,None)
    gps=deduplicate(r['GNSS'],t,t0)
    z=xy(gps,g['origin'])
    i=t.searchsorted(gps[:,0])
    loc=np.full(n,np.nan,dtype=complex)
    error=np.full(n,np.nan)
    loc[i]=z[:,0]+1j*z[:,1]
    error[i]=gps[:,3]
    return dict(t=t,v=v,rel=rel,valid=obs['valid'],f=floor,gps=loc,error=error)


def prepare(job,config,h,prior):
    s,part,i=job
    f,a,_,seed=paths(job)
    with np.load(seed,allow_pickle=False) as data:
        t,start=data['t'],data['start']
    with np.load(f,allow_pickle=False) as d:
        r={k:d[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        if s=='2018':
            empty=not len(d['AHRS'])
        else:
            with np.load(a,allow_pickle=False) as aux:
                empty=not len(aux['a'])
    # Recording-level absence is a reporting stratum only.
    g,_=geo(s)
    absorb(h,t,start,*r.values(),g['origin'],g['levels'])
    w=encode(r,start,g,len(t),config)
    np.testing.assert_allclose(t,w['t'],rtol=0.,atol=1.e-7)
    if i==0 or empty:
        k=len(t)//2
        small=encode({key:x[x[:,0]<=t[k-1]] for key,x in r.items()},start,g,k,config)
        for key,v in small.items():
            np.testing.assert_allclose(v,w[key][:k],rtol=0.,atol=1.e-7)
    ref=xy(start[None],g['origin'])[0]
    w.update(begin=np.array(ref[0]+1j*ref[1]),level=np.array(start[3]),origin=g['origin'],
             natural=np.array(empty),pressure=np.array(bool(len(r['PRES']))))
    fname=p.path(job)
    check(digest(fname)==prior[fname.name],'Signal index')
    with np.load(fname,allow_pickle=False) as signals:
        np.testing.assert_allclose(signals['t'],t,rtol=0.,atol=1.e-7)
        if part=='train':
            np.testing.assert_allclose(signals['z'][0],w['begin'],rtol=0.,atol=1.e-6)
        else:
            check({'mark','z'}.isdisjoint(signals.files),'Wrong partition')
    return w


def main():
    src=version()
    check(not LOCAL.resolve().is_relative_to(HERE.parent),'External storage')
    LOCAL.mkdir(parents=True,exist_ok=True)
    h=sha256()
    cfg=load_config()
    keys=p.ready()
    counts={}
    manifest={}
    for part in ('train','validation'):
        c=Counter()
        for job in jobs(part):
            w=prepare(job,cfg,h,keys)
            f=file(job)
            if f.exists():
                with np.load(f,allow_pickle=False) as a:
                    check(set(w)==set(a.files),'Features')
                    for k,x in w.items():
                        np.testing.assert_array_equal(x,a[k])
            else:
                np.savez(f,**w)
            manifest[f.name]=digest(f)
            c.update(walks=1,ticks=len(w['v']),gps=int(np.isfinite(w['gps']).sum()),
                     missing=int(w['natural']),cuts=int(job[2]==0 or w['natural']))
            if not job[2]:
                print(part,job[0],dict(c),flush=True)
        counts[part]=c
    check(src==version() and p.ready()==keys,'Source changed')
    import json
    a=LOCAL/'manifest.json'
    if a.exists():
        check(json.loads(a.read_text('utf8'))==manifest,'Cached files changed')
    else:
        a.write_text(json.dumps(manifest,sort_keys=True),encoding='utf8')
    save('inputs',dict(source=src,counts=counts,replay=h.hexdigest(),index=digest(a)))
    print(counts,flush=True)


def ready():
    import json
    d=read('inputs')
    f=LOCAL/'manifest.json'
    check(version()==d['source'] and digest(f)==d['index'],'Archive mismatch')
    return json.loads(f.read_text('utf8'))


def load(job,index):
    f=file(job)
    check(index[f.name]==digest(f),'Modified motion')
    with np.load(f,allow_pickle=False) as data:
        return dict(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
