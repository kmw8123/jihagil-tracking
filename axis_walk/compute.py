"""Generate private display inputs for the comparison. Do not import any evaluation labels."""
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import cv2
import numpy as np
from map_motion import motion, surface
from outage.replay import ids
from . import HERE, stamps, MODES, prepare, bearing, particles, terrain
from .prepare import LOCAL, sv


def source():
    return prepare.source() | terrain.source() | bearing.source() | stamps(
        'compute.py particles.py terrain.json bearing.json ../outage/replay.py')


def directions(i,a,geo,corrected):
    model=motion.Motion(geo.angle,motion.coefficients(i))
    hd,q=bearing.load(i) if corrected else (a['velocity'],a['quality'])
    raw=np.where(abs(hd)>0.,hd,a['velocity'])
    vals=zip(a['heading'],raw,a['turn'],a['rise'],strict=True)
    step=np.array([.5*sum(model.tick(*v)) for v in vals])
    return step,q


def events(a,b,mode,step,quality):
    age=a[mode+'_age']
    zeros=np.zeros(12)
    for j,t in enumerate(age):
        obs=(a['wifi'][j],a['support'][j]) if t==0. else (zeros,zeros)
        yield (b[mode][j],t,step[j],a['turn'][j],particles.unit(step[j]),quality[j],
               a['rise'][j],b['pressure'][j+1],a['gps'][j],b['z'][j],b['w'][j],*obs)


def path(i,mode,kind):
    return LOCAL/(kind+'-'+mode+'-'+prepare.inputs.cache.name(i))


def worker(job):
    i,mode,kind=job
    cv2.setNumThreads(1)
    a,b=prepare.load(i)
    geo=surface.surface(a)
    plan=terrain.load(i) if kind!='flat' else None
    step,q=directions(i,a,geo,kind!='old')
    state=particles.Cloud(geo,a['launch'].item(),plan)
    t=perf_counter()
    pairs=[state.tick(*r) for r in events(a,b,mode,step,q)]
    elapsed=perf_counter()-t
    z,w=map(np.array,zip(*pairs,strict=True))
    if not np.isfinite(z).all() or not np.isfinite(w).all() or not (w[:,0]>0.).all():
        raise ValueError('Incomplete cloud')
    p=path(i,mode,kind)
    np.savez(p,z=z,w=w,step=step)
    return p.name,sv.train.digest(p),round(elapsed,3)


def manifest(group,kind):
    return LOCAL/('output-'+group+'-'+kind+'.json')


def load(group,i,mode,kind):
    if i not in ids(group):
        raise ValueError('Different split')
    p=path(i,mode,kind)
    meta=sv.train.jsonfile(manifest(group,kind))
    if meta['source']!=source() or sv.train.digest(p)!=meta['files'][p.name]:
        raise ValueError('Changed predictions')
    with np.load(p,allow_pickle=False) as f:
        return f['z'],f['w'],f['step']


def main(group,kind):
    if kind not in ('angle','old','flat') or group not in ('development','regression'):
        raise ValueError('Unknown experiment')
    if group=='regression':
        from .decision import selected
        selected()
    src=source()
    batch=ids(group)
    jobs=[(i,m,kind) for m in MODES for i in batch]
    with ProcessPoolExecutor(max_workers=4) as pool:
        files={}
        for (i,m,_),(n,h,seconds) in zip(jobs,pool.map(worker,jobs),strict=True):
            files[n]=h
            if i==batch[-1]:
                print(group,m,kind,len(files),seconds,flush=True)
    if src!=source():
        raise ValueError('Source changed')
    sv.train.dump(manifest(group,kind),dict(source=src,files=files))


if __name__=='__main__':
    main(*sys.argv[1:])
