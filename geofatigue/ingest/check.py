"""Local research-only sensor diagnostics. No coordinates, phone identity or row exports."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'summary.json'
ALLOW={
    '1100851.csv':'6dcb601e20d87b715a5d5916b55719de9766cbc1b60f8a3e736552b9463d89c9',
    '1100914.csv':'4e17f98a5f0d50400a039e89115f8735fda6714ed9d67966a69f78fb611302db',
    '1100878.csv':'4f618664db7e51921e81682e830e06eef2fef72002cf2839ea152a02b8f94988',
}
COLUMNS=(*range(11),18,19,20)
NAMES=('time','gFx','gFy','gFz','ax','ay','az','wx','wy','wz','P(Pa)','yaw','pitch','roll')
G=9.81
norm=lambda x: np.linalg.norm(x,axis=-1)


def require(ok):
    if not ok:
        raise ValueError('Unrecognized input or inconsistent aggregate')


def _parse(blob):
    """Discard all unlisted columns. Only elapsed milliseconds exist in the working matrix."""
    try:
        head=blob.split(b'\n',1)[0].decode('utf-8-sig').rstrip('\r').split(',')
        require(len(head)==22 and tuple(head[i] for i in COLUMNS)==NAMES)
        source=np.loadtxt(io.BytesIO(blob),skiprows=1,delimiter=',',usecols=COLUMNS,
                         dtype=[('clock','S24'),('sensor','<f8',(13,))],ndmin=1)
        require(len(source)>1)
        t=source['clock']
        require(np.all(np.char.endswith(t,b'Z')) and np.all(np.char.str_len(t)==24))
        times=np.char.rstrip(t,b'Z').astype('datetime64[ms]')
        require(not np.any(np.isnat(times)))
        dt=(times-times[0]).astype('int64')
        vals=source['sensor']
        require(np.isfinite(vals).all() and np.all(np.diff(dt)>0))
        return np.column_stack((dt,vals))
    except (IndexError,TypeError,UnicodeError,ValueError,OverflowError):
        raise ValueError('Invalid sensor header, clocks or non-finite data') from None


def _read(name):
    require(name in ALLOW)
    base=Path(os.environ['LOCALAPPDATA'])/'Jihagil'/'geofatigue-3.1'
    path=base/name
    require(not path.is_symlink() and path.resolve()==path and path.is_file())
    with path.open('rb') as f:
        payload=f.read()
    require(sha256(payload).hexdigest()==ALLOW[name])
    return _parse(payload)


def vertical(angles):
    """Hypothesis only. Pitch and roll in degrees, no yaw calibration."""
    _,p,r=np.deg2rad(angles).T
    return np.column_stack((np.cos(p)*np.sin(r),-np.sin(p),-np.cos(p)*np.cos(r)))


def quaternion(angles):
    """Test one intrinsic Z-X-Y convention only, scalar first."""
    y,p,r=np.deg2rad(angles).T/2
    cy,cp,cr=np.cos(y),np.cos(p),np.cos(r)
    sy,sp,sr=np.sin(y),np.sin(p),np.sin(r)
    return np.column_stack((cy*cp*cr-sy*sp*sr,cy*sp*cr-sy*cp*sr,
                            cy*cp*sr+sy*sp*cr,sy*cp*cr+cy*sp*sr))


def checks(x,n):
    """Compare observed orientation changes to gyro without crossing a file boundary."""
    i=np.arange(0,len(x)-n,n)
    dt=x[i+n,0]-x[i,0]
    i=i[(dt>0)&(dt<200)]
    w=x[:,7:10]
    u=vertical(x[:,11:14])
    rates=np.column_stack((-np.cross(w,u),norm(w)))
    increments=(rates[1:]+rates[:-1])*(.0005*np.diff(x[:,0]))[:,None]
    accum=np.vstack((np.zeros((1,4)),np.cumsum(increments,axis=0)))
    integrated=accum[i+n]-accum[i]
    q=quaternion(x[:,11:14])
    angle=2*np.arccos(np.clip(np.abs(np.sum(q[i]*q[i+n],axis=1)),0,1))
    return np.column_stack((u[i+n]-u[i],integrated,angle))


def rnd(x):
    return round(float(x),6)


def dist(v):
    require(len(v)>0 and np.isfinite(v).all())
    return [rnd(z) for z in np.percentile(v,[10,50,90])]


def compare(blocks,n):
    b=np.vstack([checks(x,n) for x in blocks])
    delta=b[:,:3]
    integrated=b[:,3:6]
    corr=np.diag(np.corrcoef(np.column_stack([delta,integrated]).T)[:3,3:])
    residual={name:dist(norm(delta-scale*integrated)) for name,scale in
              [('w_as_rad_s',1.),('w_as_deg_s',np.pi/180),('no_rotation',0.),('reversed',-1.)]}
    excess=np.rad2deg(b[:,7]-b[:,6])
    return dict(accepted=len(b),excluded=sum((len(x)-1)//n for x in blocks)-len(b),
                corr_xyz=[rnd(x) for x in corr],vector_error=residual,
                full_angle_excess_over_90deg=int(np.sum(excess>90)))


def repeats(blocks,cols):
    return int(sum(np.all(np.diff(x[:,cols],axis=0)==0,axis=1).sum() for x in blocks))


def pressure_health(blocks):
    gaps=[]
    total=filled=changed=changed_rows=0
    for x in blocks:
        t=x[:,0].astype(np.int64)
        # A changed value does not establish when hardware actually sampled it.
        q=t[1:][np.diff(x[:,10])!=0]
        changed_rows+=len(q)
        gaps.append(np.diff(q))
        stop=t[-1]//500
        total+=int(stop)
        def occupancy(sequence):
            j=np.maximum(0,(sequence-1)//500)
            return len(np.unique(j[j<stop]))
        filled+=occupancy(t)
        changed+=occupancy(q)
    gap=np.concatenate(gaps)
    p=np.concatenate([x[:,10] for x in blocks])
    envelope=lambda v:int(np.sum((v>=250)&(v<=1150)))
    return dict(numeric_distribution=dist(p),as_hpa_in_envelope=envelope(p),
                as_pa_in_envelope=envelope(p/100),
                changed_rows=changed_rows,between_changes_ms=dist(gap) if len(gap) else None,
                closed_half_seconds=total,with_any_row=filled,with_value_change=changed)


def summarize(blocks):
    require(len(blocks)==3)
    t=np.concatenate([np.diff(x[:,0]) for x in blocks])
    raw=np.vstack(blocks)
    gf,lin,w,angles=raw[:,1:4],raw[:,4:7],raw[:,7:10],raw[:,11:14]
    u=vertical(angles)
    hypotheses={}
    for key,x in [('gF_only',gf),('gF_plus_a_over_g',gf+lin/G),('gF_minus_a_over_g',gf-lin/G)]:
        corr=np.diag(np.corrcoef(np.column_stack((x,u)).T)[:3,3:])
        hypotheses[key]=dict(norm=dist(norm(x)),norm_sd=rnd(np.std(norm(x))),
                             error_to_vertical=dist(norm(x-u)),corr_xyz=[rnd(z) for z in corr])
    channels={'gF':slice(1,4),'a':slice(4,7),'w':slice(7,10),
              'pressure':slice(10,11),'angles':slice(11,14)}
    return dict(files=len(blocks),rows=len(raw),adjacent_pairs=len(t),
        nonfinite=int(np.sum(~np.isfinite(raw))),duplicate_or_reversed=int(sum(t<=0)),
        interval_ms=dist(t),gaps_over_200ms=int(sum(t>200)),
        same_adjacent={k:repeats(blocks,v) for k,v in channels.items()},
        pressure=pressure_health(blocks),gF_hypotheses=hypotheses,
        linear_norm=dist(norm(lin)),w_norm=dist(norm(w)),
        angle_abs_p99=[rnd(z) for z in np.percentile(np.abs(angles),99,axis=0)],
        axis_comparison={str(n):compare(blocks,n) for n in (5,10)})


def run():
    # Do not expose per-file stats or raw rows through the public entry point.
    marker=sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    data=summarize([_read(name) for name in ALLOW])
    return dict(schema=1,parser_sha256_lf=marker,
        input_set_sha256=sha256(''.join(sorted(ALLOW.values())).encode()).hexdigest(),
        research_only=True,ground_truth=False,sensor_timestamps_verified=False,
        converted_for_tracking=False,model_training=False,device_verified=False,aggregate=data)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save',action='store_true')
    args=cli.parse_args()
    report=run()
    require(not OUTPUT.is_symlink())
    if args.save:
        if OUTPUT.exists():
            old=json.loads(OUTPUT.read_text('utf8'))
            require(old.get('input_set_sha256')==report['input_set_sha256']
                    and old.get('aggregate')==report['aggregate'])
        with OUTPUT.open('w',encoding='utf8',newline='\n') as f:
            json.dump(report,f,allow_nan=False,indent=2)
            f.write('\n')
    else:
        require(report==json.loads(OUTPUT.read_text('utf8')))
    print('Verified aggregate diagnostics for the three authorized training files')
