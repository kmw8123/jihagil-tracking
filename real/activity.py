"""Sensor-only activity posteriors. Inference does not require network access or sklearn."""
import functools
from pathlib import Path
import numpy as np
from inertial.motion import at

CLASSES = ('walking','stair_up','stair_down','stationary')
HERE = Path(__file__).resolve().parent
FILE = HERE/'weights'/'activity.npz'
N = 128
TAPER = np.hanning(N)


def norm(v):
    return np.sqrt((v*v).sum(axis=-1))


def summarize(y):
    # Each window is self-contained. Orient by mean gravity within the past window.
    m = y.mean(axis=1,keepdims=True)
    z = y-m
    sd = np.sqrt(np.mean(z*z,axis=1))
    zz = z / np.maximum(sd[:,None],.015)
    dy = np.diff(y,axis=1)
    p = np.abs(np.fft.rfft(z*TAPER,axis=1))[:,1:33]**2
    p /= np.maximum(.001,p.sum(axis=1,keepdims=True))
    return np.column_stack([sd,np.abs(z).mean(1),z.max(1),-z.min(1),
      (zz**3).mean(1), (zz**4).mean(1),np.abs(dy).mean(1),np.abs(dy).max(1),
      p.argmax(1),p.max(1),*[p[:,j:k].sum(1) for j,k in ((0,2),(2,4),(4,6),(6,11),(11,20),(20,32))],
      *[(zz[:,:-j]*zz[:,j:]).mean(1) for j in (8,12,16,20,24,28,32,36,40,48,56,64)]])


def extract(a,g=None):
    # Acceleration in m/s^2 and angular velocity in radians/s.
    up = a.mean(axis=1,keepdims=True)
    up = up/np.maximum(.1,norm(up)[:,:,None])
    vertical = (a*up).sum(-1)
    horiz = norm(a-up*vertical[:,:,None])
    axes = [norm(a),vertical,horiz]
    if g is not None:
        spin = (g*up).sum(-1)
        axes += [norm(g),spin,norm(g-up*spin[:,:,None])]
    return np.column_stack([summarize(x) for x in axes]).astype('f')


@functools.lru_cache(maxsize=1)
def params():
    with np.load(FILE,allow_pickle=False) as z:
        return dict(z)


def evaluate(x,mode,weights=None):
    w = weights if weights is not None else params()
    root,left,right,feature,threshold,value = [w[mode+'_'+k] for k in ('root','left','right','feature','threshold','value')]
    node = np.broadcast_to(root,(len(x),len(root)))
    ii = np.arange(len(x))[:,None]
    for _ in range(9):
        node = np.where(x[ii,feature[node]]<=threshold[node],left[node],right[node])
    return value[node].mean(1,dtype='d').astype('f')


def observe(t,a,g):
    t = np.asarray(t,dtype=float)
    if t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Expected increasing, finite ticks')
    out = np.full((len(t),4),.25,dtype='f')
    for i in range(0,len(t),512):
        grid = t[i:i+512,None]-np.arange(N-1,-1,-1)[None,:]/50.
        x,ok = at(a,grid,.16)
        y,good = at(g,grid,.16)
        usable = np.mean(ok&np.isfinite(x).all(-1),axis=1)>=.95
        gyro = np.mean(good&np.isfinite(y).all(-1),axis=1)>=.95
        for include,name in ((True,'full'),(False,'acc')):
            idx = np.flatnonzero(usable&(gyro==include))
            if idx.size:
                xx = extract(np.nan_to_num(x[idx]),np.nan_to_num(y[idx]) if include else None)
                out[i+idx] = evaluate(xx,name)
    return out
