"""Causal phone rotation increments vs previously used optical development sessions."""
import os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from carry_evidence import running as ref
from tracking.motion import at
from .inertial import prefix
from .collect import HERE,hashfile,save

LENGTHS=(.5,2.,6.)
RATES=('grid','native')


def signature():
    return {k:hashfile(p) for k,p in [('running',HERE/'running.py'),('imu',HERE/'inertial.py'),
                        ('reference',ref.HERE/'running.py'),('files',ref.HERE/'manifest.json')]}


def rotations(stream,t,method):
    """Return orientation at a half-second boundary. Never read a later gyro sample."""
    if not len(t) or stream[0,0]>t[0] or np.any(abs(np.diff(t)-.5)>1.e-7):
        raise ValueError('Incomplete timeline')
    if method=='grid':
        clock=np.arange((len(t)-1)*25+1)/50+t[0]
    elif method=='native':
        g=stream[:,0]
        clock=np.union1d(t,g[(g>=t[0])&(g<=t[-1])])
    else:
        raise ValueError(method)
    gyro,ok=at(stream,clock,.08)
    if not ok.all():
        raise ValueError('Clock gap')
    # At a boundary between samples, extrapolate only the last received value.
    # New intervals use the next actual measurement once received.
    vec=np.zeros_like(gyro)
    live=np.linalg.norm(gyro,axis=1)<20.
    vec[1:]=(gyro[1:]+gyro[:-1])*.5*np.diff(clock)[:,None]*(live[:-1]&live[1:])[:,None]
    r=prefix(Rotation.from_rotvec(vec).as_matrix())
    index=clock.searchsorted(t)
    np.testing.assert_allclose(clock[index],t,atol=1.e-9,rtol=0.)
    return r[index]


def angle(a,b):
    trace=(a.reshape(len(a),9)*b.reshape(len(b),9)).sum(1)
    return np.degrees(np.arccos(np.clip((trace-1.)*.5,-1.,1.)))


def metrics(err):
    return dict(mean=round(float(err.mean()),4),median=round(float(np.median(err)),4),
                p90=round(float(np.percentile(err,90)),4))


def session(i):
    folder=Path(os.environ['JIHAGIL_DATA'])/'carry-evidence01'
    if not all((folder/f'run{i}-{k}').is_file() for k in ref.FILES):
        raise FileNotFoundError('Prepare the previously used running development cache first')
    # Verified local files only.
    paths=[ref.fetch(i,k) for k in ref.FILES]
    qa,row=ref.session(i)
    if row is None or not qa['sync']['usable']:
        raise ValueError('Unsynchronized optical reference')
    raw=loadmat(paths[0],simplify_cells=True)
    body,=[v for k,v in raw.items() if not k.startswith('_')]
    r=body['RigidBodies']['Rotations'].T
    g=np.loadtxt(paths[2])
    g[:,0]+=float(np.loadtxt(paths[3]))
    t=np.arange(0,row['end']+.1,.5)
    prediction={k:rotations(g,t,k) for k in RATES}
    for method,p in prediction.items():
        n=len(t)//2
        np.testing.assert_allclose(rotations(g[g[:,0]<=t[n]],t[:n+1],method),p[:n+1],atol=1.e-9,rtol=0.)
    out={}
    for length in LENGTHS:
        h=int(2*length)
        ix=np.arange(4,len(t)-h,h)
        frames=np.rint(t[ix]*ref.HZ).astype(int)
        f=int(length*ref.HZ)
        good=np.array([j>=3 and j+f+3<len(r) and row['valid'][j-3:j+f+4].all() for j in frames])
        ix=ix[good]
        frames=frames[good]
        if not len(ix):
            raise ValueError('No full intervals')
        reference=[angle(r[frames+offset],r[frames+offset+f]) for offset in (-3,0,3)]
        result=dict(n=len(ix),excluded=int((~good).sum()),observed=metrics(reference[1]))
        for key,p in prediction.items():
            observed=angle(p[ix],p[ix+h])
            result[key]=metrics(abs(observed-reference[1]))
            result[key]['shifted_mae']=[round(float(abs(observed-u).mean()),4) for u in reference]
        out[str(length)]=result
    return out


def main():
    result=dict(source=signature(),sessions={})
    for i in range(4):
        key='AB'[i//2]+'_'+ref.MODES[i%2]
        stats=session(i)
        print(key,[(h,v['n'],v['grid']['mean'],v['native']['mean']) for h,v in stats.items()],flush=True)
        result['sessions'][key]=stats
    if signature()!=result['source']:
        raise ValueError('Source changed')
    save('running',result)


if __name__=='__main__':
    main()
