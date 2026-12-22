"""Causal vertical distance head. Only accelerometer and gyroscope features."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
DILATIONS=(1,2,4)
PAST=2*sum(DILATIONS)
MAX_STEP=.16  # floors per 0.5 s

def features(o):
    # Last two X columns are pressure-derived. Avoid even loading them for the classifier.
    vec=np.asarray(o['X'])[:,:86].copy()
    # Drop signed turn averages; observed turn magnitude can still signal a switchback.
    vec[:,[4,47]]=np.abs(vec[:,[4,47]])
    r=np.column_stack((vec,np.abs(o['turn'])))
    if not np.isfinite(r).all():raise ValueError("Invalid IMU input")
    return r

@lru_cache(maxsize=1)
def weights():
    with np.load(HERE/'weights.npz',allow_pickle=False) as z:return dict(z)

def forward(x,w):
    # Left padding at *each* layer exactly matches a causal convolution.
    for i,skip in enumerate(DILATIONS):
        a=np.pad(x,((skip*2,0),(0,0)))
        k=w['k'+str(i)]
        x=sum(a[j*skip:j*skip+len(x)]@k[j] for j in range(3))
        x=np.maximum(0.,x+w['b'+str(i)])
    return MAX_STEP*softmax(x@w['out']+w['bias'],axis=-1)[:,1:]

def rates(o,w=None):
    if w is None:w=weights()
    x=np.clip((features(o)-w['mean'])/w['scale'],-5.,5.)
    x[~o['valid']]=0.
    return np.where(o['valid'][:,None],forward(x,w),0.)

def decode(r,valid,start,levels):
    """Integrate signed motion in one bout. Keep multiple levels in a single bout."""
    levels=np.asarray(levels)
    if np.any(np.diff(levels)<=0) or start not in levels:raise ValueError('Missing floor')
    location=int(np.searchsorted(levels,start))
    seq=np.full(len(r),start,dtype=float)
    distance=0.
    quiet=0
    direction=0
    for i,(up_down,ok) in enumerate(zip(r,valid,strict=True)):
        u=up_down[1]-up_down[0]
        sign=np.sign(u)
        if not ok or abs(u)<.004:
            quiet+=1
            if quiet>=10 or not ok:
                distance=0.
                direction=0
        else:
            quiet=0
            if sign!=direction and distance>0:
                distance=max(0.,distance-abs(u))
            else:
                if sign!=direction:distance=0.
                direction=sign
                distance+=abs(u)
                if distance>=.55:
                    location=min(max(location+int(direction),0),len(levels)-1)
                    distance-=1.
        seq[i]=levels[location]
    return seq
