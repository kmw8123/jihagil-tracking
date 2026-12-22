"""Diagnostics over the last eight seconds of measured phone IMU, no pose labels."""
import numpy as np
from tracking.motion import at

DIMENSIONS=('tilt_deg','axial_rotation_deg','acceleration_rms_m_s2')
G=9.80665


def features(acc,gyro,ends,start):
    """Compute orientation and intensity summaries using only samples at or before ends."""
    ends=np.asarray(ends,float)
    query=ends[:,None,None]-np.arange(399,-1,-1).reshape(1,8,50)/50.
    a,ok_a=at(acc,query,.16)
    w,ok_w=at(gyro,query,.16)
    ok=ok_a&ok_w&np.isfinite(a).all(-1)&np.isfinite(w).all(-1)
    a=np.where(ok[...,None],a,0.)
    w=np.where(ok[...,None],w,0.)
    count=ok.sum(axis=-1)
    mean=a.sum(axis=2)/np.maximum(1,count[...,None])
    norm=np.linalg.norm(mean,axis=2)
    up=mean/np.maximum(norm[...,None],1e-9)
    tilt=np.degrees(np.arccos(np.clip((up[:,1:]*up[:,:-1]).sum(2),-1.,1.))).max(1)
    gyro_sum=(w*up[:,:,None,:]).sum(axis=(2,3))/50.
    rotation=np.degrees(abs(gyro_sum)).max(1)
    sq=(np.linalg.norm(a,axis=3)-G)**2
    rms=np.sqrt((sq*ok).sum((1,2))/np.maximum(1,count.sum(1)))
    good=((ends-start>=8.-1e-7)&(count.min(1)>=40)&(count.sum(1)>=360)&(norm.min(1)>=G/2))
    return np.where(good[:,None],np.c_[tilt,rotation,rms],np.nan)


def thresholds(features):
    usable=features[np.isfinite(features).all(1)]
    if len(usable)<4:raise ValueError('Insufficient valid training windows')
    cuts=np.quantile(usable,[.25,.75],axis=0).T
    return {k:list(map(float,q)) for k,q in zip(DIMENSIONS,cuts,strict=True)}


def bands(x,cuts):
    low,high=cuts
    known=np.isfinite(x)
    return {'lower':known&(x<low),'middle':known&(x>=low)&(x<high),
            'upper':known&(x>=high),'unavailable':~known}
