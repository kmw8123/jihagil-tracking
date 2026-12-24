"""Recompute no-radio horizontal steps from development sensor streams only."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits
from tracking.source import ROOT,LOCAL
from tracking import motion,attitude
from compass.features import observe
from heading_drift.model import variants
from step_vector.run import vector
from vertical_stride.guard import apply_guard
from vertical_stride.stream import load_config
from floor_integral.run import speed
from signal_match.train import source,target
from signal_match.baseline import path
from signal_match.features import magnetic
from recovery.refresh import deduplicate
from path_align import cache as prepare
from display_loss import check

HERE=Path(__file__).resolve().parent
COUNTS={'2018':15,'2019':9,'2020':13,'2022':24,'2025':2}
CHANNELS=('ACCE','GYRO','PRES','GNSS')
PREFIX=32


def read_walk(year,i):
    check(year in COUNTS and type(i)==int and i in range(COUNTS[year]),'Development only')
    job=(year,'validation',i)
    with np.load(path(job),allow_pickle=False) as f:
        t0=float(f['start'][0])
    with np.load(source(job),allow_pickle=False) as f:
        data={k:f[k] for k in CHANNELS}
        if year=='2018':
            data['AHRS']=f['AHRS']
        else:
            with np.load(LOCAL/year/'ahrs'/source(job).name,allow_pickle=False) as g:
                data['AHRS']=g['a']
    with np.load(target(job),allow_pickle=False) as f:
        data['MAGN']=f['MAGN'][:,[0,2,3,4]]
    check(all(np.isfinite(v).all() and (np.diff(v[:,0])>=0).all() for v in data.values()),
          'Invalid source clock')
    return t0,data


def displacement(t0,data):
    raw={k:data[k] for k in CHANNELS}
    o=motion.encode(raw,t0)
    t=o['t']
    turn=attitude.propagate(raw,t0,t)
    _,hd,conf=observe(data['AHRS'],dict(o,turn=turn))
    gyro=np.exp(1j*(np.cumsum(turn)-.5*turn))
    offset=lfilter([.018],[1.,-.982],hd*gyro.conj()*conf)
    state=dict(turn=turn,gyro=gyro,az=offset,old=motion.predict(o,speed()))
    direct=variants(o,state,data['AHRS'])[0]['direct']
    v=apply_guard(o,vector(direct),*load_config())
    # Absolute heading availability across the 25 last-value samples.
    grid=t[:,None]+np.arange(-24,1)*.02
    _,ok=motion.at(data['AHRS'],grid,.16)
    stats=Counter(ticks=len(t),walks=1,imu_missing=int((~o['valid']).sum()),
          p_start_missing=int(not np.isfinite(o['p'][0])),p_missing=int(np.isnan(o['p'][1:]).sum()),
          gps_unobserved=len(t)-len(deduplicate(raw['GNSS'],t,t0)),
          ahrs_empty=int((~ok.any(1)).sum()),
          moving_no_heading=int(((abs(direct['az'])==0.)&(abs(v)>.01)).sum()),
          moving_no_ahrs=int(((~ok.any(1))&(abs(v)>.01)).sum()))
    return t,v,stats

import subprocess


def expected(t0,w,n):
    t=t0+.5*np.arange(1,n+1)
    grid=np.r_[t0-np.arange(74,-1,-1)/50,
               (t[:,None]-np.arange(24,-1,-1)/50).ravel()]
    def read(k,g):
        x,ok=motion.at(w[k],g,.16)
        return np.where(ok[...,None],x,np.nan)
    imu=np.column_stack([read(k,grid) for k in ('ACCE','GYRO')])
    valid=(np.isfinite(imu[75:]).all(1).reshape(-1,25).sum(1)>=18)
    ahrs=read('AHRS',(t[:,None]+np.arange(-24,1)*.02).ravel())
    pressure=motion.median_pressure(w['PRES'],np.r_[t0,t])
    fixes=deduplicate(w['GNSS'],t,t0)
    gps=np.full((n,3),np.nan)
    gps[t.searchsorted(fixes[:,0])]=fixes[:,1:]
    mag,ok=magnetic(t,w['ACCE'],np.column_stack([w['MAGN'][:,0],w['MAGN']]))
    return dict(imu=imu,valid=valid,ahrs=ahrs,pressure=pressure,gps=gps,
                mag=np.where(ok[:,None],mag[:,:3],np.nan))


def compare(js,t0,data,n):
    tail=t0+.5*n
    packets={k:x[(x[:,0]>=t0-3.5)&(x[:,0]<=tail)].tolist() for k,x in data.items()}
    doc=dict(start=t0,n=n,packets=packets)
    js.stdin.write(json.dumps(doc,allow_nan=False,separators=(',',':')).encode()+b'\n')
    js.stdin.flush()
    out=json.loads(js.stdout.readline())
    maximum={}
    for k,ref in expected(t0,data,n).items():
        pred=np.array(out[k],float)
        check(pred.shape==ref.shape and np.array_equal(np.isnan(pred),np.isnan(ref)),
              'Availability mismatch '+k)
        dif=abs(pred-ref)[np.isfinite(ref)]
        maximum[k]=float(dif.max(initial=0.))
        check(maximum[k]<=1e-8,'Numerical difference '+k)
    return maximum


def stamp():
    names=('__init__.py clock.mjs check.mjs audit.py ../tests/test_timing_guard.py '
           '../tracking/motion.py ../tracking/attitude.py ../compass/features.py '
           '../heading_drift/model.py ../step_vector/run.py ../vertical_stride/model.py '
           '../vertical_stride/training.json ../vertical_stride/guard.py ../vertical_stride/guard.json '
           '../vertical_stride/stream.py ../floorflow/v3.py ../floorflow/teacher_v3.json '
           '../floors/model.py ../floorflow/model.py ../models/ipin2025/speed.npz '
           '../signal_match/features.py ../recovery/refresh.py ../signal_match/baseline.py '
           '../signal_match/train.py ../signal_match/extract.py ../path_align/cache.py '
           '../path_align/dev-none.json ../display_loss/prepare.py ../display_loss/dev-none.json')
    return {k:hashlib.sha256((HERE/k).read_bytes() if k.endswith('.npz')
             else (HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in names.split()}


def main():
    source_hash=stamp()
    counts=Counter()
    maxdiff=Counter()
    seen=set()
    with subprocess.Popen(['node',str(HERE/'check.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as js:
        try:
            for site,i,w in prepare.walks('none'):
                check((site,i) not in seen and not {'POSI','truth','mark','marks'}&set(w),'Input')
                seen.add((site,i))
                t0,data=read_walk(site,i)
                t,v,c=displacement(t0,data)
                check(np.array_equal(t,w['t']),'Source clock')
                counts.update(c)
                n=min(len(t),PREFIX)
                short={k:x[x[:,0]<=t[n-1]] for k,x in data.items()}
                pt,pv,_=displacement(t0,short)
                check(n-1<=len(pt)<=n and np.array_equal(pt,t[:len(pt)]),'Prefix clock')
                err=compare(js,t0,data,n)
                counts.update(js_ticks=n,python_prefix_ticks=len(pt))
                err.update(v=float(abs(v-w['v']).max()),prefix_v=float(abs(pv-v[:len(pt)]).max()))
                for k,x in err.items():
                    check(np.isfinite(x) and x<=1.e-8,'Unexpected deviation '+k)
                    maxdiff[k]=max(maxdiff[k],x)
                if len(seen)%10==0:
                    print(len(seen),counts['ticks'],flush=True)
        finally:
            js.stdin.close()
            js.wait(timeout=20)
            check(js.returncode==0,'JS execution')
    check(len(seen)==63 and counts['ticks']==56533 and stamp()==source_hash,'Coverage or edits')
    report=dict(source=source_hash,counts=dict(counts),maximum=dict(maxdiff),atol=1e-8,prefix=PREFIX)
    out=HERE/'audit.json'
    if out.exists():
        check(json.loads(out.read_text('utf8'))==report,'Changed replay')
    else:
        with out.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,allow_nan=False,indent=2)
            f.write('\n')
    print(counts,maxdiff,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
