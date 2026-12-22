"""Training-only IMU and drift checks. No index, map or external data access."""
from pathlib import Path
import os,sys,hashlib,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('JIHAGIL_DATA',str(ROOT.parent/'station-guide/research/tracking-95-cache'))
import numpy as np
from scipy.signal import lfilter
from tracking.attitude import integrate
from tracking.motion import HZ,DT,N,at,norm
from indoor24.ingest import CACHE
from indoor24.train import speed
NET=ROOT/'indoor24/speed.npz'

def integrated_rate(g,t):
    """Causal zero-order hold with an explicit 160 ms maximum age."""
    x=g[:,0];v=g[:,1:4]
    dt=np.diff(x).clip(0,.16)
    integral=np.vstack((np.zeros(3),np.cumsum(v[:-1]*dt[:,None],axis=0)))
    def until(grid):
        k=np.searchsorted(x,grid,side='right')-1
        ok=k>=0
        k=np.maximum(k,0)
        partial=(grid-x[k]).clip(0,.16)
        return (integral[k]+partial[:,None]*v[k])*ok[:,None]
    return (until(t)-until(t-1/HZ))*HZ

def angular(g,a,valid):
    R=integrate(g)
    alpha=1-np.exp(-1/HZ)
    up=lfilter([alpha],[1,alpha-1],(R@a[...,None])[...,0],axis=0)
    up/=np.maximum(.01,norm(up)[:,None])
    u=(R.transpose(0,2,1)@up[...,None])[...,0]
    spin=(g*u).sum(1)
    c=u[:,1]
    proj=(spin-c*g[:,1])/np.maximum(.15,1.-c*c)
    w=np.where(abs(c)<.92,proj,spin)
    # Independent finite angle of screen-top projection about the same stable vertical.
    axis=R[:,:,1]
    prev=np.vstack(([0.,1.,0.],axis[:-1]))
    dot=lambda x,y:np.sum(x*y,axis=1)
    finite=np.arctan2(dot(np.cross(prev,axis),up),dot(prev,axis)-dot(prev,up)*dot(axis,up))
    finite=np.where(abs(c)<.92,finite*HZ,spin)
    reduce=lambda x:np.where(valid,x,0.)[3*N:].reshape(-1,N).sum(1)/HZ
    return dict(base=reduce(w.clip(-5,5)),finite=reduce(finite.clip(-5,5)),
        unclipped=reduce(w),simple=reduce(spin.clip(-5,5))),Counter(
        integrated=int(sum(valid)),near_vertical=int(sum(valid&(abs(c)>=.92))),
        rate_clipped=int(sum(valid&(abs(w)>5.))))

def variants(a,g,o):
    t=o['t']
    grid=np.r_[-np.arange(3*N-1,-1,-1)/HZ,
               (t[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ).ravel()]
    acc,va=at(a,grid,.16)
    gyro,vg=at(g,grid,.16)
    good=va&vg
    rot,stats=angular(gyro,acc,good)
    np.testing.assert_allclose(rot['base'],o['turn'],atol=1e-8)
    alt,_=angular(integrated_rate(g,grid),acc,good)
    rot.update(hold_integral=alt['base'],opposite=-o['turn'])
    return rot,stats

def evaluate_turns(o,rot,v):
    y=o['y']
    target=y[:,1]+1j*y[:,2]
    target=target-target[0]
    k=np.flatnonzero(abs(target)>=3.)
    if not len(k) or k[0]==len(target)-1:return None
    j=k[0]
    idx=np.searchsorted(o['t'],y[j:,0],side='right')-1
    ok=(idx>=0)&(y[j:,0]-o['t'][idx]<=.501)&o['valid'][idx]
    if not ok[0]:return None
    theta=np.cumsum(rot)-.5*rot
    offsets=np.cumsum(DT*v*np.exp(1j*theta))
    est=offsets[idx]
    if abs(est[0])<1e-6:return None
    aligned=est[1:]*np.exp(1j*np.angle(target[j]/est[0]))
    gt=target[j+1:]
    err=np.abs(aligned-gt)
    radial=abs(aligned)-abs(gt)
    transverse=np.sqrt(np.maximum(err**2-radial**2,0.))
    angle=np.degrees(abs(np.angle(aligned*gt.conjugate())))
    angle[(abs(gt)<3.)|(abs(aligned)<.1)]=np.nan
    dt=y[j+1:,0]-y[j,0]
    return np.c_[dt,err,radial,transverse,angle,ok[1:]]

def segment_check(o,v):
    y=o['y']
    times=o['t']
    tick=np.searchsorted(times,y[:,0],side='right')
    turn=np.cumsum(o['turn'])-.5*o['turn']
    path=np.r_[0.,np.cumsum(v*DT*np.exp(1j*turn))]
    truth=norm(np.diff(y[:,1:3],axis=0))
    pred=abs(np.diff(path[tick]))
    span=np.diff(y[:,0])
    valid=np.diff(np.r_[0,np.cumsum(o['valid'])][tick])
    use=(span>=1.5)&(span<=90)&(valid>=1.7*span)&(truth<=3.8*span)
    return np.c_[span,truth,pred,use]

def distribution(v):
    z=np.asarray(v)
    z=z[np.isfinite(z)]
    if not len(z):return {'n':0}
    return dict(n=len(z),mean=float(np.mean(z)),p10=float(np.percentile(z,10)),
                median=float(np.median(z)),p90=float(np.percentile(z,90)))

def period(a):
    t,e,r,h,ang,valid=a.T
    good=valid>0
    e=np.where(good,e,np.inf)
    return dict(n=len(t),missing=int((~good).sum()),pct5=100*float(np.mean(e<=5)),
        pct3=100*float(np.mean(e<=3)),err_m=distribution(e),radial_signed_m=distribution(r[good]),
        radial_abs_m=distribution(abs(r[good])),angular_component_m=distribution(h[good]),
        direction_deg=distribution(ang[good]),missed_radius=int(np.sum(good&(abs(r)>5))),
        missed_direction=int(np.sum(good&(abs(r)<=5)&(e>5))))

def assess(comparisons):
    out={}
    for name,rows in comparisons.items():
        data=np.vstack(rows)
        out[name]=dict(all=period(data),early=period(data[data[:,0]<=10]),
             late=period(data[data[:,0]>30]),after60=period(data[data[:,0]>60]))
    return out

def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(float,np.floating)):return round(float(v),6)
    if isinstance(v,np.integer):return int(v)
    return v

def run():
    files=sorted((CACHE/'records/train').glob('*.npz'))
    if len(files)!=7255:raise ValueError('Incomplete train cache')
    net=dict(np.load(NET,allow_pickle=False))
    stat=Counter();paths=defaultdict(list);chords=[]
    sub=defaultdict(list);allturn=defaultdict(list)
    for i,path in enumerate(files):
        with np.load(path,allow_pickle=False) as raw:
            a,g=raw['ACCE'],raw['GYRO']
        with np.load(CACHE/'features/train'/path.name,allow_pickle=False) as f:
            o=dict(f)
        t=o['t'];valid=o['valid']
        stat['recordings']+=1
        stat['after_start_labels']+=len(o['y'])-1
        if not len(t):
            stat['empty_features']+=1
            stat['empty_labels_after_start']+=len(o['y'])-1
            continue
        if np.any(np.diff(t)<=0) or np.any(np.diff(a[:,0])<0) or np.any(np.diff(g[:,0])<0):
            raise ValueError('Unsorted timestamps')
        aligned=len(a)==len(g) and np.array_equal(a[:,0],g[:,0])
        stat['same_imu_timestamps']+=int(aligned)
        for key,x in [('a',a),('g',g)]:
            dt=np.diff(x[:,0])
            mag=norm(x[:,1:4])
            stat[key+'_samples']+=len(x)
            stat[key+'_duplicate_times']+=int(np.sum(dt==0))
            stat[key+'_gap_160ms']+=int(np.sum(dt>.16))
            stat[key+'_paths_gap_160ms']+=int((dt>.16).any())
            stat[key+'_all_zero_xyz']+=int(np.sum(mag==0))
            paths[key+'_period_ms'].append(1000*np.median(dt))
            paths[key+'_first_seconds'].append(x[0,0])
            paths[key+'_last_minus_last_label_s'].append(x[-1,0]-o['y'][-1,0])
            paths[key+'_median_norm'].append(np.median(mag))
            paths[key+'_p99_norm'].append(np.percentile(mag,99))
        v=np.where(valid,speed(o['X'],net),0.)
        stat['ticks']+=len(t)
        stat['invalid_ticks']+=int((~valid).sum())
        stat['paths_invalid_ticks']+=int((~valid).any())
        stat['speed_below_010_valid']+=int(np.sum((v<.10)&valid))
        stat['speed_above_250_valid']+=int(np.sum((v>2.5)&valid))
        stat['zero_valid']+=int(np.sum((v==0)&valid))
        stat['turn_over_90_degrees_in_half_second']+=int(np.sum(abs(o['turn'])>np.pi/2))
        paths['speed_mean_valid'].append(np.mean(v[valid]) if valid.any() else np.nan)
        paths['speed_peak_mps'].append(np.max(v))
        chords.append(segment_check(o,v))
        baseline=evaluate_turns(o,o['turn'],v)
        if baseline is not None:
            allturn['existing'].append(baseline)
            clean_name='valid_all_ticks' if valid.all() else 'gap_in_ticks'
            allturn[clean_name].append(baseline)
        # Deterministic content-independent subsample for more costly gyro diagnostics.
        if i%7==0:
            stat['variant_recordings']+=1
            rot,counts=variants(a,g,o)
            stat.update(counts)
            if baseline is not None:
                for key,rate in rot.items():
                    q=evaluate_turns(o,rate,v)
                    if q is None:raise ValueError('Different variant support')
                    sub[key].append(q)
        if i%1000==999:print('train only',i+1,flush=True)
    d,actual,estimated,usable=np.vstack(chords).T
    good=(usable>0)&(actual>=3)
    segment=dict(total=len(d),usable=int((usable>0).sum()),usable3m=int(good.sum()),
        actual_mps=distribution(actual[good]/d[good]),signed_error_mps=distribution((estimated[good]-actual[good])/d[good]),
        abs_error_mps=distribution(abs(estimated[good]-actual[good])/d[good]),
        ratio=distribution(estimated[good]/actual[good]),too_slow_half=int(np.sum(good&(estimated<actual*.5))),
        too_fast_double=int(np.sum(good&(estimated>2*actual))))
    result=dict(source='indoor24 training only',net_sha256=hashlib.sha256(NET.read_bytes()).hexdigest(),
        counts=stat,paths={k:distribution(v) for k,v in paths.items()},chords=segment,
        heading_paths=len(allturn['existing']),variant_paths=len(sub['base']),
        heading=assess(allturn),variants=assess(sub))
    (HERE/'train_report.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(stat)
    print({k:clean(v['late']['pct5']) for k,v in result['variants'].items()})
if __name__=='__main__':run()
