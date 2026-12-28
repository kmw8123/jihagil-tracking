"""Calibrate the app half-second output on turning staircases. Never access test."""
import base64
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy
from scipy.optimize import least_squares
from attitude_gap.data import paths
from tracking.train import xy
from tracking.source import LOCAL

HERE=Path(__file__).resolve().parent
PACE=Path(os.environ['LOCALAPPDATA'])/'Jihagil/graphwalker-20374956/stride-ffp1-wu-v1.bin'
WEIGHTS=LOCAL/'vertical_modes/landing-slope-v1.json'
TRAIN={'2019':range(40,50),'2020':range(76,78)}
VALID={'2019':9,'2020':13,'2022':24}

def check(ok,msg):
    if not ok:raise ValueError(msg)

def files():
    names=('PLAN.md','fit.py','speed.mjs','replay.mjs','../../imu_bridge/input.mjs',
           '../../imu_bridge/live.mjs','../../phone_ticks/live.mjs','../../stride_bridge/live.mjs',
           '../../attitude_gap/data.py','../../tracking/train.py','../../pace_transfer/portable.json')
    return {p:sha256((HERE/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in names}

def jobs(phase):
    check(phase in ('train','validation'),'Development only')
    for year in VALID:
        for i in (range(VALID[year]) if phase=='validation' else TRAIN.get(year,range(65,89))):
            yield year,phase,i

def raw(job):
    check(job in jobs(job[1]),'Unexpected partition')
    src,att,*_=paths(job)
    with np.load(src,allow_pickle=False) as f,np.load(att,allow_pickle=False) as q:
        parts=[]
        for name,k in [('ACCE',1),('GYRO',4),('PRES',6),('a',11)]:
            r=(q if k==11 else f)[name]
            if not len(r):continue
            check(np.isfinite(r).all() and (np.diff(r[:,0])>=0).all() and
                  r.shape[1]==(2 if k==6 else 4),'Sensor schema')
            r=r[r[:,0]>=0]
            y=np.zeros((len(r),5),dtype='<f8')
            y[:,0]=r[:,0];y[:,1]=k;y[:,2:1+r.shape[1]]=r[:,1:]
            parts.append(y)
    a=np.vstack(parts)
    return a[np.argsort(a[:,0],kind='stable')].tobytes()

@contextmanager
def node(corrected=False):
    cmd=['node','--single-threaded',str(HERE/'replay.mjs'),str(PACE)]
    if corrected:cmd.append(str(WEIGHTS))
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def send(data):
        proc.stdin.write(base64.b64encode(data)+b'\n')
        proc.stdin.flush()
        row=proc.stdout.readline()
        check(bool(row),'Replay aborted')
        return np.asarray(json.loads(row),float)
    try:yield send
    finally:
        proc.stdin.close()
        proc.stdout.close()
        check(proc.wait()==0,'Replay error')

def integrate(a,j):
    return np.diff(np.r_[0j,np.cumsum(a)][j])

def chunks(y,a,correction=None):
    t=y[:,0]
    n=len(a)
    check((np.diff(t)>0).all() and t.min()>=0 and n>0 and a.shape==(n,5),'Clock')
    j=np.minimum(np.floor(t*2).astype(int),n)
    v=a[:,0]+1j*a[:,1]
    d=integrate(v,j)
    basis=np.column_stack([integrate(v*x,j) for x in a[:,2:4].T])
    delta=np.diff(t)
    truth=np.linalg.norm(np.diff(xy(y,y[0,1:3]),axis=0),axis=1)
    valid=integrate(a[:,4],j).real
    test=integrate(correction[:,0]+1j*correction[:,1],j) if correction is not None else d
    return np.rec.fromarrays((truth,delta,np.diff(y[:,3])!=0,d,basis[:,0],basis[:,1],valid,test),
            names='truth,dt,vertical,original,slow,fast,valid,candidate')

def read(phase):
    from contextlib import nullcontext
    fingerprint=sha256()
    out={}
    with node() as base,(node(True) if phase=='validation' else nullcontext()) as other:
        for job in jobs(phase):
            src=raw(job)
            fingerprint.update(src)
            a=base(src)
            b=other(src) if other else None
            if b is not None:
                check(np.array_equal(a[:,2:],b[:,2:]),'Feature drift')
                c=json.loads(WEIGHTS.read_text())['reduce']
                np.testing.assert_allclose(a[:,:2]*(1-a[:,2:4]@c)[:,None],b[:,:2],atol=1e-10,rtol=0)
            with np.load(paths(job)[0],allow_pickle=False) as f:y=f['POSI']
            fingerprint.update(y.astype('<f8').tobytes())
            out[job]=chunks(y,a,b)
            if len(out)%6==0:print(phase,len(out),flush=True)
    return out,fingerprint.hexdigest()

def pairs(batches,years):
    return np.concatenate([d for (y,_,_),d in batches.items() if y in years]).view(np.recarray)

def trainable(q):
    return q.vertical & (q.truth>=1) & (q.dt>=2) & (q.dt<=120) & (q.valid>=1.8*q.dt) & ((abs(q.slow)+abs(q.fast))>1e-8)

def run(q,c):
    return q.original-c[0]*q.slow-c[1]*q.fast

def learn(batches,years):
    groups=[]
    for year in years:
        q=pairs(batches,[year])
        q=q[trainable(q)]
        if len(q):groups.append(q)
    check(len(groups)>0,'Missing training support')
    # 10 cm/s soft L1, per-site mean; 1 cm/s ridge at unit correction.
    def loss(c):
        blocks=[]
        for q in groups:
            e=(abs(run(q,c))-q.truth)/q.dt
            robust=e*np.sqrt(2/(np.sqrt(1+(e/.10)**2)+1))
            blocks.append(robust/np.sqrt(len(e)*len(groups)))
        return np.concatenate([*blocks,.01*c])
    result=least_squares(loss,[.2,.2],bounds=(0,.65),gtol=1e-12,ftol=1e-12,xtol=1e-12)
    check(result.success,'Optimizer')
    return result.x

def metrics(q,c=None):
    old=abs(q.original)
    new=abs(run(q,c) if c is not None else q.candidate)
    def summary(keep):
        a,b=abs(old[keep]-q.truth[keep]),abs(new[keep]-q.truth[keep])
        if not len(a):return dict(n=0)
        good=lambda x:dict(mae=round(float(np.mean(x)),6),median=round(float(np.median(x)),6),
                           over3=int((x>3).sum()),over5=int((x>5).sum()))
        return dict(n=len(a),before=good(a),after=good(b),better=int((a>b+1e-6).sum()),worse=int((b>a+1e-6).sum()),
                    lowCoverage=int(np.sum(q.valid[keep]<1.8*q.dt[keep])))
    return dict(floorChange=summary(q.vertical),sameFloor=summary(~q.vertical),
                returning=summary(q.vertical&(q.truth<1)),eligible=int(trainable(q).sum()))

def save(p,d):
    text=json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    check(not p.is_symlink(),'Refuse link')
    if p.exists():check(json.loads(p.read_text('utf8'))==d,'Changed result '+p.name)
    else:
        with p.open('x',encoding='utf8',newline='\n') as f:f.write(text)

def main(phase):
    check(phase in ('train','validation'),'Unknown phase')
    deps=files()
    frozen=HERE/'fit.json'
    check(LOCAL.resolve() not in (HERE,*HERE.parents) and HERE.parents[1] not in WEIGHTS.resolve().parents,'Use external cache')
    if phase=='validation':
        lock=json.loads(frozen.read_text('utf8'))
        check(lock['code']==deps and lock['model']==sha256(WEIGHTS.read_bytes()).hexdigest(),'Changed fit')
    data,sha=read(phase)
    check(files()==deps,'Replay source changed')
    report=dict(code=deps,source=sha,phase=phase,independent=False,fieldVerified=False,
                python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,sessions=len(data))
    if phase=='train':
        q=pairs(data,VALID)
        check(len(data)==36 and q.vertical.sum()==288,'Unexpected stair group')
        result={}
        for year in VALID:
            sub=pairs(data,[year])
            c=learn(data,sorted(set(VALID)-{year}))
            result[year]=metrics(sub,c)
        coef=learn(data,sorted(VALID))
        save(WEIGHTS,dict(version=1,reduce=coef.tolist()))
        report.update(model=sha256(WEIGHTS.read_bytes()).hexdigest(),siteHoldout=result,fit=metrics(q,coef))
        print('Local coefficients',coef,'training pairs',report['fit']['eligible'])
        save(frozen,report)
    else:
        stair=pairs(data,['2019','2020'])
        check(len(data)==46 and stair.vertical.sum()==20,'Development split mismatch')
        report.update(model=lock['model'],stairs=metrics(stair),
            years={year:metrics(pairs(data,[year])) for year in VALID},all=metrics(pairs(data,VALID)))
        print('Development',report['stairs'],report['all'])
        save(HERE/'validation.json',report)

if __name__=='__main__':main(sys.argv[1])
