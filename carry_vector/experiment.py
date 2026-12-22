"""Causal horizontal motion from Tyrex phone IMU. A trains, B validates."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from tracking.motion import at
from field_turn.inertial import prefix
from carry_evidence import running as ref

HERE=Path(__file__).resolve().parent
HZ=ref.HZ
RATE=100
LIMIT=.5
SEED=20261222


def files(i):
    if i not in range(4):
        raise ValueError('Only the registered A/B development sessions')
    cache=Path(os.environ['JIHAGIL_DATA'])/'carry-evidence01'
    parts=[cache/f'run{i}-{k}' for k in ref.FILES]
    if not all(p.is_file() for p in parts):
        raise FileNotFoundError('Needs the existing A and B development cache')
    return [ref.fetch(i,k) for k in ref.FILES]


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(length<1.e-8):
        raise ValueError('No usable vertical direction')
    return x/length


def project(acc,gyro,end):
    """Project device axes onto the horizontal plane. No optical data or yaw hint."""
    grid=np.arange(end*RATE+1)/RATE
    times=gyro[:,0]
    clock=np.union1d(grid,times[(times>=0)&(times<=end)])
    g,valid=at(gyro,clock,.08)
    a,ok=at(acc,grid[1:],.08)
    if not (valid.all() and ok.all() and np.isfinite(g).all() and np.isfinite(a).all()):
        raise ValueError('Missing samples')
    vec=np.zeros_like(g)
    vec[1:]=.5*(g[1:]+g[:-1])*np.diff(clock)[:,None]
    r=prefix(Rotation.from_rotvec(vec).as_matrix())[clock.searchsorted(grid[1:])]
    # A 1s mean estimates vertical in the inertial frame. Use all completed
    # samples up to 3s back. No future data can affect a completed second.
    means=(r@a[:,:,None]).reshape(end,RATE,3).mean(1)
    init=unit(means[0])
    up=means.copy()
    up[1:]+=means[:-1]
    up[2:]+=means[:-2]
    up=unit(up)
    # Level each second by the shortest 3D rotation to the initial vertical.
    axis=np.cross(up,init)
    rot=np.arctan2(np.linalg.norm(axis,axis=1),up@init)
    correct=Rotation.from_rotvec(axis*(rot/np.linalg.norm(axis,axis=1).clip(1.e-9))[:,None])
    east=unit(np.cross(init,np.eye(3)[np.argmin(abs(init))]))
    basis=east+1j*np.cross(init,east)
    h=basis @ correct.as_matrix()
    return np.einsum('bi,btij->btj',h,r.reshape(end,RATE,3,3))


def relative(axes,idx):
    """Relative horizontal course under the assumption of consistent carriage."""
    if not 0<=idx<len(axes):
        raise ValueError('Invalid initial interval')
    initial=axes[idx].mean(0)
    phase=axes @ initial.conj()
    mean=phase.mean(1)
    point=1.+0j
    u=np.empty(len(mean),complex)
    for k,z in enumerate(mean):
        if abs(z)>1.e-6:
            point=z/abs(z)
        u[k]=point
    local=phase.reshape(len(phase),10,-1).mean(-1)*u.conj()[:,None]
    change=u*np.r_[u[0],u[:-1]].conj()
    features=np.c_[local.real,local.imag,abs(mean),change.real,change.imag]
    return u,features


def origin(row,extended=False):
    # Explicit privilege, equivalent to knowing one initial straight segment
    # and its endpoint. Never re-align, even following an invalid interval.
    for first in range(1,row['end'] if extended else min(row['end'],6)):
        x=ref.reference(row,first,1)
        if x is not None and x[0]>=LIMIT:
            return first+1
    raise ValueError('No starting direction available')


def xy(row):
    return row['pos'][:,0]+1j*row['pos'][:,1]


def load(i):
    _,accfile,gyrofile,shift=files(i)
    qa,row=ref.session(i)
    if row is None or not qa['sync']['usable']:
        raise ValueError('Failed previously registered timing checks')
    offset=float(np.loadtxt(shift))
    acc,gyro=np.loadtxt(accfile),np.loadtxt(gyrofile)
    for channel in (acc,gyro):
        channel[:,0]+=offset
    start=origin(row,extended=True)
    first,last=(start-1)*HZ,start*HZ
    initial=xy(row)[last]-xy(row)[first]
    u,extra=relative(project(acc,gyro,row['end']),start-1)
    half=row['end']//2
    partial=project(acc[acc[:,0]<=half],gyro[gyro[:,0]<=half],half)
    a,b=relative(partial,start-1)
    np.testing.assert_allclose(u[:half],a,rtol=0.,atol=1.e-9)
    np.testing.assert_allclose(extra[:half],b,rtol=0.,atol=1.e-9)
    return dict(row,start=start,heading=initial/abs(initial),angle=u,
                features=np.c_[row['x'],extra].astype('f4'))


def train(rows):
    feats=[]
    base=[]
    labels=[]
    for r in rows:
        q=xy(r)
        for i in range(r['start'],r['end']):
            if ref.reference(r,i,1) is None:
                continue
            y=q[(i+1)*HZ]-q[i*HZ]
            labels.append(y/(r['heading']*r['angle'][i]))
            feats.append(r['features'][i])
            base.append(r['x'][i])
    y=np.array(labels)
    def model(x,label):
        return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=5,
            random_state=SEED,n_jobs=1).fit(x,label)
    return dict(vector=model(feats,np.c_[y.real,y.imag]),distance=model(base,abs(y)),
                average=float(abs(y).mean()),count=len(y))


def estimate(net,x,feat,angle,heading):
    """Complete second k uses IMU through k+1. No optical labels after startup."""
    forward=angle*heading
    speed=net['distance'].predict(x)
    v=net['vector'].predict(feat)
    return dict(still=0.*forward,straight=np.full_like(forward,net['average']*heading),
                rotate=net['average']*forward,speed=speed*forward,
                vector=forward*(v[:,0]+1j*v[:,1]))


def direction(pred,target):
    if np.any(abs(target)<1.e-8):
        raise ValueError('Undefined reference direction')
    return np.where(abs(pred)<1.e-8,180.,abs(np.degrees(np.angle(pred*target.conj()))))


def measure(error):
    return dict(mae=ref.rounded(np.mean(error)),p90=ref.rounded(np.percentile(error,90)))


def offsets(r,views,h):
    q=xy(r)
    first=np.arange(r['start'],r['end']-h+1,h)
    ix=np.array([i for i in first if ref.reference(r,i,h) is not None],dtype=int)
    good=np.array([all(ref.reference(r,i,h,s) is not None for s in (-3,3)) for i in ix],bool)
    if not len(ix) or not good.any():
        raise ValueError('No comparable intervals')
    y=q[(ix+h)*HZ]-q[ix*HZ]
    use=abs(y)>=LIMIT
    d=np.array([q[(ix[good]+h)*HZ+s]-q[ix[good]*HZ+s] for s in (-3,0,3)])
    result={}
    for key,v in views.items():
        p=np.array([v[i:i+h].sum() for i in ix])
        result[key]=dict(vector_m=measure(abs(p-y)),length_m=measure(abs(abs(p)-abs(y))),
                         angle_deg=measure(direction(p[use],y[use])),
                         time_shift_mae_m=np.mean(abs(p[good]-d),axis=1).round(5).tolist())
    return dict(n=len(ix),excluded=len(first)-len(ix),angle_n=int(use.sum()),
                shift_n=int(good.sum()),magnitude_m=ref.rounded(abs(y).mean()),scores=result)


def course(r,views):
    # Without a starting yaw, rotations between consecutive 1s predictions
    # are gauge-invariant. No replacement by the previous optical heading.
    q=xy(r)
    ix=np.arange(r['start'],r['end']-1,2)
    use=[i for i in ix if ref.reference(r,i,2) is not None and
         np.min(abs(np.diff(q[i*HZ:(i+2)*HZ+1:HZ])))>=LIMIT]
    j=np.array(use,int)
    y=(q[(j+2)*HZ]-q[(j+1)*HZ])*(q[(j+1)*HZ]-q[j*HZ]).conj()
    return dict(n=len(j),excluded=len(ix)-len(j),angle_change_deg={
        k:measure(direction(p[j+1]*p[j].conj(),y)) for k,p in views.items() if k!='still'})


def cumulative(r,views):
    q=xy(r)
    ix=np.arange(r['start']+1,r['end']+1)*HZ
    ok=r['valid'][ix]
    y=q[ix[ok]]-q[r['start']*HZ]
    result={}
    for key,p in views.items():
        error=abs(np.cumsum(p[r['start']:])[ok]-y)
        result[key]=dict(measure(error),pass3=int((error<=3.).sum()),pass5=int((error<=5.).sum()))
    return dict(n=len(y),excluded=int((~ok).sum()),position_m=result)


def validate(net,i):
    r=load(i)
    fields=[r[key] for key in ('x','features','angle')]
    views=estimate(net,*fields,r['heading'])
    half=r['end']//2
    cut=estimate(net,*(x[:half] for x in fields),r['heading'])
    for k,p in views.items():
        np.testing.assert_allclose(p[:half],cut[k],atol=1.e-9,rtol=0.)
    return dict(anchor_second=r['start'],initial_rule_met=r['start']<=6,
                waiting_valid_seconds=int(r['valid'][3*HZ:(r['start']+1)*HZ:HZ].sum()),
                intervals={str(h):offsets(r,views,h) for h in (1,3,5)},
                course=course(r,views),cumulative=cumulative(r,views))


def snapshot():
    return {p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE/'PLAN.md',HERE/'experiment.py',ref.HERE/'manifest.json',
                      ref.HERE/'running.py',HERE.parent/'field_turn'/'inertial.py',
                      HERE.parent/'carry_distance'/'model.py',HERE.parent/'tracking'/'motion.py')}


def main():
    code=snapshot()
    training=[load(i) for i in (0,1)]
    net=train(training)
    origins={ref.digest(files(i)[0]) for i in (0,1)}
    if len(origins)!=2 or origins&{ref.digest(files(i)[0]) for i in (2,3)}:
        raise ValueError('Repeated training or validation source')
    result=dict(code=code,training_count=net['count'],seed=SEED,
                train_average_m=ref.rounded(net['average']),
                features=int(net['vector'].n_features_in_),development={})
    for i in (2,3):
        key=ref.MODES[i-2]
        dev=validate(net,i)
        result['development'][key]=dev
        print(key,dev['anchor_second'],dev['course'],dev['cumulative'],flush=True)
        for k,r in dev['intervals'].items():
            print(k,r['n'],r['angle_n'],{a:[s[j]['mae'] for j in ('vector_m','length_m','angle_deg')]
                                       for a,s in r['scores'].items()},flush=True)
    if code!=snapshot():
        raise ValueError('Source drift')
    out=HERE/'metrics.json'
    if out.is_file() and json.loads(out.read_text('utf8'))!=result:
        raise ValueError('Unexpected aggregate drift')
    if not out.exists():
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
