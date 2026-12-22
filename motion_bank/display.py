"""Ablate single hypothesis and display; unrestricted coordinate is diagnostic only."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from .validate import (HERE,ROOT,load,cache,source,path,mode,grade,success,
                       streak,YEARS,VAL,MODES,verify,checksum,collect)
from .model import shown,NAMES,stable


def follow(d,z,cluster):
    local = z[:,NAMES.index('local')]
    raw = d['prior'].copy()
    ok = np.isfinite(raw).all(1)
    raw[ok,:2] = np.c_[local.real,local.imag][ok]
    blended = cluster[:,0]+1j*cluster[:,1]
    control = np.where(abs(local-blended)<=6.,local,blended)
    return dict(unrestricted=raw,capped=shown(d,local),conservative=shown(d,control),
                momentum=stable(raw,d['t'],d['start'][0],d['ref'].item(),d['v']))


def movement(path,d):
    good = np.isfinite(path).all(1)
    usable = good[1:]&good[:-1]
    step = np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)[usable]
    sensed = abs(d['v'][1:][usable])
    return np.array([len(step),step.sum(),sensed.sum(),(step>=1.49999).sum(),
                     (step>3.).sum()],float)


def one(job):
    a = load(cache(*job))
    motion = load(path(job))
    out = {}
    for k in MODES:
        d = mode(motion,k)
        cluster = a[k+'_cluster']
        tracks = follow(d,a[k+'_z'],cluster)
        tracks.update(prior=d['prior'],cluster=cluster,greedy=a[k+'_greedy'])
        out[k]=(grade(job,d,tracks),{n:movement(f,d) for n,f in tracks.items()})
    with np.load(source(job),allow_pickle=False) as f:t=f['POSI'][1:,0]
    return out,t


def package(rows,k):
    rec = [(q[k][0],t) for q,t in rows]
    stats = collect([r for r,t in rec])
    ref = json.loads((HERE/(k+'.json')).read_text())
    for group in ref:
        for tag in ('cluster','greedy','prior'):
            assert ref[group]['all'][tag]==stats[group]['all'][tag]
    motion = {}
    for n in stats['all']['all']:
        count,total,imu,cap,jumps = sum(r[k][1][n] for r,t in rows)
        motion[n] = dict(steps=int(count),shown_m=round(float(total),1),imu_m=round(float(imu),1),
                         ratio=round(float(total/imu),4),cap_or_more_pct=round(100*float(cap/count),2),
                         jumps=int(jumps))
        assert int(jumps)==stats['all']['all'][n]['jumps_over_3m']
    return stats,dict(motion=motion,streaks=streak(rec))


def signature():
    return {n:checksum(HERE/n) for n in ('DISPLAY.md','display.py','model.py',
               'combined.json','field.json','validation_lock.json')}


if __name__=='__main__':
    verify(HERE/'display_lock.json',signature())
    jobs = [(y,'validation',i) for y in YEARS for i in range(VAL[y])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one,jobs))
    for key in MODES:
        stats,diag = package(rows,key)
        print(key,[(k,m['pass5'],m['pass3'],m['p90_m'],m['jumps_over_3m']) for k,m in stats['all']['all'].items()])
        verify(HERE/('display_'+key+'.json'),stats)
        verify(HERE/('travel_'+key+'.json'),diag)
