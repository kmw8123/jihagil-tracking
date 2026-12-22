"""Compensate arbitrary device rotations in a past-only frame, with no compass."""
import numpy as np
from scipy.spatial.transform import Rotation
from tracking.motion import at

RATE=50
N=RATE//2


def prefix(rot):
    """Products R0 @ R1 @ ... @ Ri. Later values cannot affect the prefix."""
    if rot.ndim!=3 or rot.shape[1:]!=(3,3):
        raise ValueError('Three-dimensional transforms only')
    a=rot.copy()
    step=1
    while step<len(a):
        a[step:]=a[:-step]@a[step:]
        step*=2
    return a


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-8)


def rolling(x):
    out=x.copy()
    out[1:]+=x[:-1]
    out[2:]+=x[:-2]
    return out


def sense(t,acc,gyro,mag):
    """All rows start with receipt time. MAGN also contains a sensor timestamp."""
    if (not len(t) or np.any(abs(np.diff(t)-.5)>1.e-6) or acc.shape[1]!=4
            or gyro.shape[1]!=4 or mag.shape[1]!=5):
        raise ValueError('Bad time grid or sensor columns')
    for stream in (acc,gyro,mag):
        if np.any(np.diff(stream[:,0])<0.) or not np.isfinite(stream).all():
            raise ValueError('Invalid sensor stream')
    ticks=(t[:,None]-np.arange(N-1,-1,-1)/RATE).ravel()
    a,va=at(acc,ticks,.10)
    g,vg=at(gyro,ticks,.08)
    m,vm=at(mag,ticks,.10)
    b=m[:,1:4]
    vb=vm&(np.linalg.norm(b,axis=1)>3.)&(np.linalg.norm(b,axis=1)<300.)
    # Angular velocity is in body coordinates. Right-multiply the incremental
    # rotation to bring each sample to the frame of the first device reading.
    vg&=np.linalg.norm(g,axis=1)<20.
    vec=np.zeros_like(g)
    vec[1:]=(g[1:]+g[:-1])/(2*RATE)*(vg[1:]&vg[:-1])[:,None]
    r=prefix(Rotation.from_rotvec(vec).as_matrix())
    def block(x,valid):
        y=(r@x[:,:,None])[:,:,0]*valid[:,None]
        return y.reshape(-1,N,3).sum(1),valid.reshape(-1,N).sum(1)
    s,c=block(a,va&vg)
    field,n=block(b,vb&vg)
    field/=n.clip(1)[:,None]
    continuous=vg.reshape(-1,N).all(1)
    gravity=rolling(s)/rolling(c).clip(1)[:,None]
    magnitude=np.linalg.norm(gravity,axis=1)
    up=normalize(gravity)
    vertical=(field*up).sum(1)
    horizontal=field-vertical[:,None]*up
    length=np.linalg.norm(horizontal,axis=1)
    strength=np.linalg.norm(field,axis=1)
    ok=((n>=20)&(c>=20)&(magnitude>6.)&(magnitude<14.)&(strength>3.)&
        (strength<250.)&continuous&(rolling((~continuous).astype(int))==0))
    tilt=(up*np.vstack((up[:1],up[:-1]))).sum(1)
    valid=ok&(length>6.)&(tilt>.94)
    # Breaks isolate unreliable turns and stale histories from the next span.
    group=np.cumsum(~valid)
    return dict(mag=np.stack([strength,vertical,length],axis=1).astype('f4'),
                valid=ok,up=up.astype('f4'),horizontal=normalize(horizontal).astype('f4'),
                usable=valid,span=group)
