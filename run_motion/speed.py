"""Evaluate frozen speed estimators on selected OxIOD training sessions, never its test split."""
import os,sys,hashlib,io,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
from source import Oxford,MODES
from tracking import motion as ip
from carry import motion
import numpy as np
from threadpoolctl import threadpool_limits

MODELS={'carry':'carry/weights.json','full':'carry_motion/full.json',
        'weighted':'carry_motion/weighted_model.json','ipin':'models/ipin2025/speed.npz'}

def weights():
    w={k:json.loads((ROOT/f).read_text(encoding='utf8')) for k,f in MODELS.items() if k!='ipin'}
    with np.load(ROOT/MODELS['ipin'],allow_pickle=False) as m:w['ipin']=dict(m)
    return w

def sensor(x):
    # iPhone total acceleration (g) -> Android specific-force convention (m/s²).
    if x.ndim!=2 or x.shape[1]!=16:raise ValueError('Expected 16 IMU columns')
    u=np.column_stack([-9.80665*(x[:,7:10]+x[:,10:13]),x[:,4:7]])
    if not np.isfinite(u).all():raise ValueError('Nonfinite inertial channel')
    return u

def reference(xy):
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():raise ValueError('Expected finite XY')
    n=(len(xy)-1)//100
    return np.linalg.norm(np.diff(xy[:100*n+1:50],axis=0),axis=1).reshape(n,2).sum(1)

def predict(u,w):
    t=np.arange(len(u))/100.
    ends=np.arange(1.,(len(t)-1)//100+1.)
    if len(ends)<1:raise ValueError('Incomplete first interval')
    x,ok=motion.bins(t,u,ends)
    if not ok.all():raise ValueError('Missing IMU window')
    signals=motion.signals(x)
    values={k:motion.predict(signals,net) for k,net in w.items() if k!='ipin'}
    if 'ipin' in w:
        raw=dict(ACCE=np.c_[t,u[:,:3]],GYRO=np.c_[t,u[:,3:]],PRES=np.empty((0,2)))
        o=ip.encode(raw,0.)
        n=2*len(ends)
        if len(o['valid'])<n or not o['valid'][:n].all():raise ValueError('Missing IPIN window')
        values['ipin']=ip.predict(o,w['ipin'])[:n].reshape(-1,2).mean(1)
    for p in values.values():
        if p.shape!=ends.shape or not np.isfinite(p).all():raise ValueError('Unavailable output')
    return values

def stats(y,p):
    if not len(y):return dict(n=0)
    e=p-y
    return dict(n=len(y),target_m=float(y.mean()),predicted_m=float(p.mean()),mae_m=float(abs(e).mean()),
        bias_m=float(e.mean()),within_025=int((abs(e)<=.25).sum()),p90_m=float(np.quantile(abs(e),.9)))

def blocks(seq):
    return np.concatenate([y[:len(y)//10*10].reshape(-1,10).sum(1) for y in seq])

def aggregate(rows):
    labels=[row[0] for row in rows]
    y=np.concatenate(labels)
    out={}
    for name in list(MODELS)+['zero']:
        ps=[row[1][name] if name!='zero' else np.zeros_like(row[0]) for row in rows]
        p=np.concatenate(ps)
        high=y>=1.5
        out[name]=dict(all=stats(y,p),high=stats(y[high],p[high]),remainder=stats(y[~high],p[~high]),
            blocks10=stats(blocks(labels),blocks(ps)),
            session_mean_mae=float(np.mean([abs(a-b).mean() for a,b in zip(labels,ps)])))
    return dict(records=len(rows),models=out)

def main():
    report={}
    ox=Oxford()
    w=weights()
    total=[]
    repeated=set()
    for mode in MODES:
        bucket=[]
        quality=dict(constant_time_column=0,large_xy_steps=0,frames=0,peak_frame_xy_m=0.)
        for mi,vi in ox.pairs(mode):
            x=np.loadtxt(io.BytesIO(ox.read(mi)),delimiter=',')
            v=np.loadtxt(io.BytesIO(ox.read(vi)),delimiter=',',usecols=(0,2,3))
            if len(x)!=len(v):raise ValueError('Synchronized row count mismatch')
            u=sensor(x)
            digest=hashlib.sha256(u.astype('<f4').tobytes()).digest()
            if digest in repeated:raise ValueError('Duplicate inertial session')
            repeated.add(digest)
            p=predict(u,w)
            # Each prefix is estimated using only the first 12s of sensor input.
            early=predict(u[:1201],w)
            for k in p:np.testing.assert_allclose(early[k],p[k][:12],rtol=1e-4,atol=1e-5)
            xy=v[:,1:]
            y=reference(xy)
            step=np.linalg.norm(np.diff(xy,axis=0),axis=1)
            quality['frames']+=len(v)
            quality['constant_time_column']+=int(np.ptp(x[:,0])==np.ptp(v[:,0])==0.)
            quality['large_xy_steps']+=int((step>.1).sum())
            quality['peak_frame_xy_m']=max(quality['peak_frame_xy_m'],float(step.max()))
            bucket.append((y,p))
        report[mode]=dict(quality=quality,**aggregate(bucket))
        total.extend(bucket)
        print(mode,quality,flush=True)
    report['pooled']=aggregate(total)
    for key,data in report.items():
        print(key, [(k,s['all']['n'],round(s['all']['target_m'],3),round(s['all']['mae_m'],3),
                    round(s['all']['bias_m'],3),round(s['blocks10']['mae_m'],3)) for k,s in data['models'].items()])
    (HERE/'speed.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n',encoding='utf8',newline='\n')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
