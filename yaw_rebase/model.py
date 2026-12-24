"""Causal positions from a common gyro offset sequence. No development labels."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from attitude_gap.backup import align, local, training_cloud
from attitude_gap.model import check
from tracking.motion import encode, predict
from tracking.attitude import propagate


def vector(t,s,raw,speed):
    check(set(raw)=={'ACCE','GYRO','PRES'},'Only accelerometer, gyro and pressure may enter')
    check(t.ndim==1 and len(t)>0 and np.isfinite(t).all() and
          np.allclose(t,s[0]+.5*np.arange(1,len(t)+1),rtol=0,atol=1.e-7),'Invalid sampling clock')
    o=encode(dict(raw,END=np.array([[t[-1]+.001]])),s[0])
    np.testing.assert_allclose(o['t'],t,rtol=0,atol=1.e-7)
    w=propagate(raw,s[0],t)
    return .5*predict(o,speed)*np.exp(1j*(np.cumsum(w)-.5*w))


class Atlas:
    def __init__(self,marks):
        self.origin={}
        self.rows=defaultdict(list)
        for job,y in marks.items():
            yr,part,_=job
            check(part=='train','No development map inputs')
            origin=self.origin.setdefault(yr,y[0,1:3].copy())
            for level,parts in training_cloud(y,origin).items():
                self.rows[(yr,level)].extend((job,z) for z in parts)

    def offset(self,job,s,v):
        year,part,_=job
        check(part in ('train','validation'),'Unsupported split')
        rows=[z for j,z in self.rows[year,s[3]] if j!=job]
        if not rows:
            return np.ones(len(v),complex)
        z=np.unique(np.concatenate(rows))
        tree=cKDTree(np.c_[z.real,z.imag])
        origin=local(s[1:3],self.origin[year])
        return align(v,origin,tree)


def clock(v):
    # Seconds from start to the middle of the current 0.5 s displacement, in minutes.
    return (np.arange(len(v))+.5)/120.


def limit(path,cap=1.5):
    check(path.ndim==1 and np.isfinite(path).all() and 0<cap<=1.5,'Invalid screen input')
    prev=0j
    out=np.empty(len(path),complex)
    for i,target in enumerate(path):
        step=target-prev
        prev=target if abs(step)<=cap else prev+cap*step/abs(step)
        out[i]=prev
    return out


def parameters(fitted,missing,omit=None):
    rows=[v for j,v in fitted.items() if j!=omit and (missing is None or j in missing)]
    check(rows and np.isfinite(rows).all(),'Empty training set')
    pts=np.array(rows)
    scale,drift=np.median(pts,axis=0)
    return dict(walks=len(rows),scale=round(float(np.clip(scale,.75,1.3)),8),
                degrees_per_minute=round(float(drift),8))


def positions(v,offset,models):
    check(v.ndim==1 and len(v)>0 and offset.shape==v.shape and np.isfinite(v).all() and
          np.allclose(abs(offset),1.,atol=1.e-8,rtol=0),'Invalid trajectory')
    rel=np.cumsum(v)
    rotated=rel*offset
    output=dict(relative=rel,forward=np.cumsum(v*offset),rebase=rotated,limited=limit(rotated))
    for name,coef in models.items():
        a,b=coef['scale'],coef['degrees_per_minute']
        check(.75<=a<=1.3 and abs(b)<=30.,'Invalid calibration')
        new=np.cumsum(v*np.exp(1j*np.deg2rad(b)*clock(v)))*offset
        output[name+'_scale']=rotated*a
        output[name+'_drift']=new
        output[name+'_both']=a*new
    return output
