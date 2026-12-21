"""Conditional 2D ADVIO replay with known start position and yaw at t=10s.
Only accelerometer and gyroscope samples enter traces(). Position references
are accessed solely by score() and historical() for the anchor and metrics.
"""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,sys,hashlib
import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
try:
    from . import transfer as tr
except ImportError:
    import transfer as tr

START=10
HERE=tr.HERE

def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a),1e-6)[:,None]
def prev(x,t):
    ix=np.searchsorted(x[:,0],t,side='right')-1
    if np.min(ix)<0:raise ValueError('No sample yet')
    return x[ix]
def horizontal(gt):return gt[:,1]+1j*gt[:,3]
def heading(gt):
    # Previous app convention. Camera forward axis is local -Z.
    w,x,y,z=gt[:,4:8].T
    h=-2*(x*z+w*y)+1j*(2*(x*x+y*y)-1)
    return h/np.maximum(abs(h),1e-8)

def rotations(rotvec):
    # Same prefix-product strategy as tracking/attitude.py, using actual inter-sample dt.
    def prefix(a):
        if len(a)<2:return a
        pair=prefix(a[:len(a)-1:2]@a[1::2])
        a[1::2]=pair
        a[2::2]=pair[:len(a[2::2])]@a[2::2]
        return a
    return prefix(Rotation.from_rotvec(rotvec).as_matrix())

def angles(a,g):
    t=g[:,0];dt=np.diff(t,prepend=t[0])
    ix=np.searchsorted(a[:,0],t,side='right')-1
    omega=g[:,1:]
    up=unit(lfilter([.03],[1,-.97],a[:,1:],axis=0))[np.maximum(0,ix)]
    legacy=-np.sum(up*omega,axis=1)
    r=rotations(omega*dt[:,None])
    measured=a[np.maximum(ix,0),1:]
    measured[ix<0]=0
    acc=(r@measured[...,None])[...,0]
    # Estimate gravity in an inertial frame with a 1 s EMA at nominal 100 Hz.
    alpha=1-np.exp(-.01)
    fixed=unit(lfilter([alpha],[1,alpha-1],acc,axis=0))
    local=(r.transpose(0,2,1)@fixed[...,None])[...,0]
    spin=(omega*local).sum(1)
    c=local[:,2]
    # Project the angular velocity of the phone's forward vector onto horizontal XZ.
    dynamic=-np.where(abs(c)<.92,(spin-c*omega[:,2])/np.maximum(.15,1-c*c),spin)
    return {name:np.cumsum(np.where(ix>=0,rate*dt,0))
            for name,rate in [('legacy',legacy),('world_up',dynamic)]}

def step_times(a):
    mag=lfilter([.25],[1,-.75],norm(a[:,1:]))
    peaks=np.flatnonzero((mag[1:-1]>10.50)&(mag[1:-1]>mag[:-2])&(mag[1:-1]>=mag[2:]))+2
    event=[START]
    for j in peaks:
        if a[j,0]-event[-1]>=.32:event.append(a[j,0])
    return np.asarray(event[1:])

def step_traces(a,g,ends):
    directions=angles(a,g)
    events=step_times(a)
    refs=np.searchsorted(g[:,0],events,side='right')-1
    anchor=np.searchsorted(g[:,0],START,side='right')-1
    steps={}
    for key,theta in directions.items():
        dx=.70*np.exp(1j*(theta[refs]-theta[anchor]))
        steps[key]=np.r_[0,np.cumsum(dx)][np.searchsorted(events,ends,side='right')]
    return directions,steps

def traces(a,g,ends,model,coef):
    if ends[-1]>min(a[-1,0],g[-1,0]):raise ValueError('Missing samples')
    assert np.array_equal(ends,np.arange(START+1,ends[-1]+1))
    directions,steps=step_traces(a,g,ends)
    pred=tr.inputs(a,g,model,ends)
    tr.apply(pred,coef)
    out={}
    for key,theta in directions.items():
        # Average headings in each completed second, retaining turn shortening.
        sample_t=ends[:,None]-np.arange(99,-1,-1)[None,:]/100
        ref=np.searchsorted(g[:,0],sample_t,side='right')-1
        origin=np.searchsorted(g[:,0],START,side='right')-1
        phasor=np.mean(np.exp(1j*(theta[ref]-theta[origin])),axis=1)
        out[key+'_steps']=steps[key]
        out[key+'_raw']=np.cumsum(phasor*pred['carry'])
        calibrated=np.cumsum(phasor*pred['carry_affine'])
        out[key+'_affine']=calibrated
        out[key+'_half']=.5*(steps[key]+calibrated)
    return out

def score(gt,offset,paths,ends):
    # A single exact initial registration. No further positions or headings in traces().
    gt=gt.copy()
    gt[:,0]-=offset
    ref=prev(gt,np.r_[START,ends])
    anchor=horizontal(ref[:1])[0]
    yaw=heading(ref[:1])[0]
    truth=horizontal(ref[1:])
    err={'stationary':abs(anchor-truth)}
    for key,path in paths.items():err[key]=abs(anchor+yaw*path-truth)
    return err

def summary(e):
    if not np.isfinite(e).all():raise ValueError('Missing position')
    return dict(n=len(e),success5=int(np.sum(e<=5)),within_5m=np.mean(e<=5),
                within_3m=np.mean(e<=3),median_m=np.median(e),
                p90_m=np.percentile(e,90),mean_m=np.mean(e))

def pooled(rows,ids,detail=False):
    elapsed=np.concatenate([np.arange(1,len(rows[i]['stationary'])+1) for i in ids])
    out={}
    for method in rows[ids[0]]:
        v=np.concatenate([rows[i][method] for i in ids])
        result=summary(v)
        if detail:
            result['elapsed']={str(lo):summary(v[(elapsed>lo)&(elapsed<=hi)])
                for lo,hi in [(0,30),(30,60),(60,120),(120,1e6)] if np.max(elapsed)>lo}
        out[method]=result
    return out

def study(ids,delay,meta):
    key='adjusted_300ms' if delay else 'provided_timestamps'
    coef=meta[key]['coefficients']
    model=tr.CarryDistance().model
    rows={}
    for seq in ids:
        a,g=tr.read(seq,['acc','gyro'])
        ends=np.arange(START+1,int(min(a[-1,0],g[-1,0]))+1,dtype=float)
        paths=traces(a,g,ends,model,coef)
        early=traces(a[a[:,0]<=22.01],g[g[:,0]<=22.01],ends[:12],model,coef)
        for name in paths:np.testing.assert_allclose(early[name],paths[name][:12],atol=1e-4)
        gt,=tr.read(seq,['gt'])
        rows[seq]=score(gt,delay,paths,ends)
        assert tr.sensor_hash(seq)==meta['sequence_arrays_sha256'][str(seq)]
    return rows

def historical():
    # The old benchmark ends at floor(gt[-1,0]); last 0.28 s on seq12 has no new IMU.
    old={}
    for seq in tr.METRO:
        a,g,gt=tr.read(seq,['acc','gyro','gt'])
        ends=np.arange(START+1,int(gt[-1,0])+1,dtype=float)
        _,steps=step_traces(a,g,ends)
        old[seq]=score(gt,0.,dict(legacy_steps=steps['legacy']),ends)
    return pooled(old,tr.METRO)

def hashes():
    names=['positions.py','transfer.py','results.json','../carry/motion.py','../carry/runtime.py']
    return {name:hashlib.sha256((HERE/name).read_text(encoding='utf8').encode('utf8')).hexdigest()
            for name in names}

def run(select):
    meta=json.loads((HERE/'results.json').read_text(encoding='utf8'))
    assert hashlib.sha256(tr.WEIGHTS.read_bytes()).hexdigest()==meta['weights_sha256']==tr.DIGEST
    if select:
        rows=study(tr.VALID,tr.OFFSET,meta)
        stats=pooled(rows,tr.VALID)
        # Fixed ranking on validation only. Stationary remains a comparison.
        choose=lambda k:(-stats[k]['success5'],stats[k]['median_m'],stats[k]['p90_m'])
        ranked=sorted((k for k in stats if k!='stationary'),key=choose)
        best=ranked[0]
        learned=next(k for k in ranked if not k.endswith('_steps'))
        print('Selected',best,'learned',learned,tr.clean(stats[best]))
        tr.write('position_selection.json',dict(selected=best,selected_learned=learned,
            validation=stats,hashes=hashes()))
        return
    pick=json.loads((HERE/'position_selection.json').read_text(encoding='utf8'))
    assert hashes()==pick['hashes']
    result=dict(selected=pick['selected'],selected_learned=pick['selected_learned'],
                original_app_horizon=historical())
    for delay in [tr.OFFSET,0.]:
        rows=study(tr.METRO+tr.OTHER,delay,meta)
        key='adjusted_300ms' if delay else 'provided_timestamps'
        metro=pooled(rows,tr.METRO,True)
        result[key]=dict(metro=metro,metro11=pooled(rows,[11]),metro12=pooled(rows,[12]),
                         other_indoor=pooled(rows,tr.OTHER))
        print(key,{m:v['success5'] for m,v in metro.items()})
    tr.write('positions.json',result)
if __name__=='__main__':run('--select' in sys.argv)
