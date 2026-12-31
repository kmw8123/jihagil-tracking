"""Lie-group attitude propagation, relative to a gravity vector observed in a gyro frame."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import lfilter
from .motion import HZ,N,at,norm

def integrate(gyr):
    d=Rotation.from_rotvec(gyr/HZ).as_matrix()
    # Prefix product in O(n) work. Each output depends on only the previous rotations.
    def prefix(a):
        if len(a)<2:return a
        child=prefix(a[0:len(a)-1:2]@a[1::2])
        a[1::2]=child
        a[2::2]=child[:len(a[2::2])]@a[2::2]
        return a
    return prefix(d)

def propagate(raw,t0,t):
    pre=t0-np.arange(3*N-1,-1,-1)/HZ
    q=t[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ
    grid=np.r_[pre,q.ravel()]
    acc,va=at(raw["ACCE"],grid,.16)
    gyr,vg=at(raw["GYRO"],grid,.16)
    r=integrate(gyr)
    smooth=1-np.exp(-1/HZ/1.0)
    u=lfilter([smooth],[1,smooth-1],(r@acc[...,None])[...,0],axis=0)
    u/=np.maximum(.01,norm(u)[:,None])
    up=(r.transpose(0,2,1)@u[...,None])[...,0]
    cos=up[:,1]
    rot=(gyr*up).sum(1)
    rate=np.where(np.abs(cos)<.92,(rot-cos*gyr[:,1])/np.maximum(.15,1-cos*cos),rot)
    rate=np.where(va&vg,np.clip(rate,-5,5),0)
    return rate[3*N:].reshape(-1,N).sum(1)/HZ
