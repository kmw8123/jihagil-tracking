"""Reproduction on the previously used ADVIO sets. Input whitelist: acc, gyro."""
from pathlib import Path
import os,sys,hashlib,json,io,zipfile
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from carry import motion
from carry.runtime import CarryDistance

LOCAL=HERE.parents[1]/'station-guide/research/tracking-90/indoor/.sensor-cache'
CACHE=Path(os.environ.get('ADVIO_CACHE',LOCAL))
WEIGHTS=HERE.parent/'carry/weights.json'
DIGEST='336f3bbba4f115a1814b23076f9e6a9624dee0021aadfddae07484083b71b82f'
CAL=[1,2,5,7]
VALID=[13,15,16]
METRO=[11,12]
OTHER=[3,4,6,8,9,10,14,17,18,19]
ALL=CAL+VALID+METRO+OTHER
FILES={'acc':'iphone/accelerometer.csv','gyro':'iphone/gyro.csv','gt':'ground-truth/pose.csv'}
OFFSET=.3

def read(seq,keys):
    # np.load reads the npz directory only, then requested columns. No location, video or VIO.
    if not set(keys).issubset(FILES):raise ValueError('Unlisted input')
    if (CACHE/f'{seq}.npz').exists():
        with np.load(CACHE/f'{seq}.npz',allow_pickle=False) as z:
            out=[z[k] for k in keys]
    else:
        stem=f'advio-{seq:02d}'
        with zipfile.ZipFile(CACHE/f'{stem}.zip') as z:
            out=[np.genfromtxt(io.BytesIO(z.read(f'{stem}/{FILES[k]}')),delimiter=',',ndmin=2) for k in keys]
    for k,x in zip(keys,out):
        if x.shape[1]!=(8 if k=='gt' else 4) or np.any(np.diff(x[:,0])<=0) or not np.isfinite(x).all():
            raise ValueError('Invalid array')
    return out

def sensor_hash(seq):
    # Validate provenance without storing samples or trajectories.
    return {k:hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()
            for k,x in zip(FILES,read(seq,list(FILES)))}

def audit(a,g,q):
    # This routine runs only on development reference poses. Results are diagnostic.
    qa=q[np.maximum(0,np.searchsorted(q[:,0],a[:,0],side='right')-1),4:8]
    w,x,y,z=qa.T
    up=np.c_[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)]
    projected=np.sum(a[:,1:4]*up,axis=1)
    speed=g[:,1:4]
    imu=np.cumsum(speed*np.diff(g[:,0],prepend=g[0,0])[:,None],axis=0)
    ref=q[::20]
    v1=ref[:-1,4:8];v2=ref[1:,4:8]
    # Imaginary part of q1.conjugate() * q2, choosing the short arc.
    vec=v1[:,:1]*v2[:,1:4]-v2[:,:1]*v1[:,1:4]-np.cross(v1[:,1:4],v2[:,1:4])
    vec*=np.sign((v1*v2).sum(1))[:,None]
    norms=np.linalg.norm(vec,axis=1)
    truth=vec*(2*np.arcsin(np.clip(norms,0,1))/np.maximum(1e-9,norms))[:,None]
    ix=np.searchsorted(g[:,0],ref[:,0],side='right')-1
    keep=(ix[:-1]>=0)&(ref[1:,0]<=g[-1,0])
    pred=np.diff(imu[ix],axis=0)[keep];truth=truth[keep]
    return dict(accel_norm_median=np.median(np.linalg.norm(a[:,1:4],axis=1)),
        acc_up_projection_median=np.median(projected),
        gyro_corr=np.diag(np.corrcoef(pred.T,truth.T)[:3,3:]),
        gyro_gain=np.sum(pred*truth,axis=0)/np.sum(pred**2,axis=0))

def audit_summary():
    dev={}
    for seq in CAL+VALID:
        a,g,q=read(seq,['acc','gyro','gt'])
        raw=audit(a,g,q)
        q[:,0]-=OFFSET
        adj=audit(a,g,q)
        dev[seq]=dict(provided=raw,adjusted=adj)
        assert 8<adj['acc_up_projection_median']<11
        assert min(adj['gyro_corr'])>.95 and max(abs(adj['gyro_gain']-1))<.04
    return dev

def window(sensor,ends):
    raw=np.column_stack([sensor[:,1:4],np.zeros_like(sensor[:,1:4])])
    X,valid=motion.bins(sensor[:,0],raw,ends)
    if not valid.all():raise ValueError('Gap detected. Do not silently omit.')
    return X[:,:,:3]

def steps(a,ends):
    # Fixed 0.70 m per peak. Record at the following sample to avoid looking ahead.
    ema=np.empty(len(a));last=0.
    for i,v in enumerate(motion.norm(a[:,1:4])):
        last=.25*v+.75*last
        ema[i]=last
    peaks=np.flatnonzero((ema[1:-1]>10.50)&(ema[1:-1]>ema[:-2])&(ema[1:-1]>=ema[2:]))+2
    event=[]
    for i in peaks:
        if not event or a[i,0]-event[-1]>=.32:event.append(a[i,0])
    return np.diff(np.searchsorted(event,np.r_[0,ends],side='right'))*.70

def inputs(a,g,model,ends):
    x=np.concatenate([window(a,ends),window(g,ends)],axis=2)
    y=motion.predict(motion.signals(x),model)
    if not np.isfinite(y).all():raise ValueError('Prediction missing')
    return dict(carry=y.astype(float),peak_070=steps(a,ends))

def reference(q,ends,delay):
    # For evaluation labels only. No extrapolation, no frame later than the adjusted endpoint.
    boundary=ends[:,None]+np.array([-1.,-.5,0.])
    tm=q[:,0]-delay
    idx=np.searchsorted(tm,boundary,side='right')-1
    if np.min(idx)<0 or np.max(boundary-tm[idx])>.02:raise ValueError('GT missing')
    pos=q[idx][:,:,[1,3]]
    length=motion.norm(np.diff(pos,axis=1)).sum(1)
    dh=np.abs(q[idx[:,0],2]-q[idx[:,-1],2])
    return length,dh,pos

def record(seq,model,delay):
    a,g=read(seq,['acc','gyro'])
    ends=np.arange(1.,np.floor(min(a[-1,0],g[-1,0]))+.1)
    scores=inputs(a,g,model,ends)
    verify=inputs(a[a[:,0]<=12],g[g[:,0]<=12],model,ends[:12])
    for k in scores:np.testing.assert_allclose(scores[k][:12],verify[k],atol=1e-5)
    q,=read(seq,['gt'])
    y,dh,p=reference(q,ends,delay)
    return dict(y=y,up=dh,pos=p,pred=scores)

def calibrate(rows):
    x=np.concatenate([rows[s]['pred']['carry'] for s in CAL])
    y=np.concatenate([rows[s]['y'] for s in CAL])
    slope,intercept=np.linalg.lstsq(np.c_[x,np.ones_like(x)],y,rcond=None)[0]
    return dict(slope=slope,intercept=intercept,mean=y.mean())

def apply(pred,coef):
    x=pred['carry']
    pred['carry_affine']=np.clip(coef['slope']*x+coef['intercept'],0.,4.)
    pred['cal_mean']=np.full_like(x,coef['mean'])
    pred['still']=np.zeros_like(x)

def error(y,p):
    e=p-y
    return dict(n=len(y),mae_m=np.mean(np.abs(e)),bias_m=np.mean(e),
                p90_m=np.percentile(abs(e),90),within_025m=np.mean(np.abs(e)<=.25),
                target_m=np.sum(y),estimate_m=np.sum(p))

def compare(rows,ids,warmup=0,detail=False):
    cat=lambda key:np.concatenate([rows[i][key][warmup:] for i in ids])
    y=cat('y');dh=cat('up')
    pos=np.concatenate([motion.norm(rows[i]['pos'][warmup:,-1]-rows[i]['pos'][warmup,0]) for i in ids])
    result=dict(n=len(y),origin_within_5m=np.mean(pos<=5),methods={})
    for name in rows[ids[0]]['pred']:
        pred=[rows[i]['pred'][name][warmup:] for i in ids]
        p=np.concatenate(pred)
        measures=error(y,p)
        if detail:
            buckets={'almost_still':y<=.15,'slow':(y>.15)&(y<.80),'walking_or_faster':y>=.80,
                     'height_change':dh>=.20}
            measures['subsets']={k:error(y[m],p[m]) for k,m in buckets.items() if m.any()}
            measures['blocks']={}
            for length in [10,30,60]:
                diff=[]
                for seq,val in zip(ids,pred):
                    res=val-rows[seq]['y'][warmup:]
                    diff.extend(abs(res[:len(res)//length*length].reshape(-1,length).sum(1)))
                if diff:
                    measures['blocks'][length]=dict(n=len(diff),mae_m=np.mean(diff),
                            p90_m=np.percentile(diff,90),within_5m_count=np.sum(np.asarray(diff)<=5),
                            within_5m=np.mean(np.asarray(diff)<=5))
        result['methods'][name]=measures
    return result

def clean(v):
    if isinstance(v,dict):return {str(k):clean(q) for k,q in v.items()}
    if isinstance(v,(list,np.ndarray)):return [clean(q) for q in v]
    if isinstance(v,(float,np.floating)):return round(float(v),7)
    if isinstance(v,np.integer):return int(v)
    return v

def write(name,r):
    (HERE/name).write_text(json.dumps(clean(r),indent=2,allow_nan=False)+'\n',encoding='utf8')

def run():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=DIGEST:raise ValueError('Different carry weights')
    assert len(set(ALL))==len(ALL)==19
    model=CarryDistance(WEIGHTS).model
    source={i:sensor_hash(i) for i in ALL}
    for key in FILES:
        assert len(set(d[key] for d in source.values()))==len(ALL)
    report=dict(weights_sha256=DIGEST,sequence_arrays_sha256=source,development_audit=audit_summary())
    for delay in [OFFSET,0.]:
        rows={s:record(s,model,delay) for s in CAL}
        coef=calibrate(rows)
        rows.update({s:record(s,model,delay) for s in VALID+METRO+OTHER})
        for r in rows.values():apply(r['pred'],coef)
        key='adjusted_300ms' if delay else 'provided_timestamps'
        report[key]=dict(coefficients=coef,
            validation=compare(rows,VALID),metro=compare(rows,METRO,detail=True),
            metro11=compare(rows,[11]),metro12=compare(rows,[12]),
            metro_after_10s=compare(rows,METRO,warmup=10),
            other_indoor=compare(rows,OTHER,detail=True))
        print(key,clean(coef))
        print({n:clean(q['mae_m']) for n,q in report[key]['metro']['methods'].items()})
    write('results.json',report)
if __name__=='__main__':run()
