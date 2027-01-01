"""Camera-free local direction from recorder accelerometer and gyro only.

Streams contain (measurement_ns, receipt_ns, x, y, z) in m/s² and rad/s.
Estimates are unit complex interval bearings. The starting rear-camera direction
defines +i, a counterclockwise turn is positive. No absolute north is inferred.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation

NS = 1_000_000_000


def _stream(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all():
        raise ValueError("Expected finite recorder rows")
    if np.any(np.diff(a[:, 0]) <= 0) or np.any(a[:, 1] < a[:, 0]):
        raise ValueError("Invalid measurement or arrival clock")
    # Late packets hold up the stream, never change an already emitted bearing.
    return a[:, 0] / NS, np.maximum.accumulate(a[:, 1]) / NS, a[:, 2:]


def _unit(z):
    return z / np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.e-12)


def _fixed_rotation(gyro):
    ts,rx,w = _stream(gyro)
    dt = np.clip(np.diff(ts,prepend=ts[0]),0.,.16)
    average = (w + np.vstack([w[:1],w[:-1]]))*.5
    rotations = Rotation.from_rotvec(average * dt[:,None]).as_matrix()
    r = np.eye(3)
    for j in range(len(ts)):
        r = r @ rotations[j]
        rotations[j] = r
    return ts,rx,rotations


def _motion(acc,gyro,t,start):
    t = np.asarray(t,float)
    if t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Expected ordered ticks in seconds')
    at,ar,a = _stream(acc)
    gt,gr,r = _fixed_rotation(gyro)
    ag = np.searchsorted(gt,at,side='right') - 1
    # Pair each accelerometer sample only with a gyro already delivered
    # when that sample arrived. A later gyro must not rewrite the pairing.
    ag=np.minimum(ag,np.searchsorted(gr,ar,side="right")-1)
    valid = ag>=0
    ag=ag[valid]
    ar = np.maximum(ar[valid],gr[ag])
    # Transform gravity-bearing measurements into a common inertial frame
    # before averaging. Both contributing packets must have arrived.
    z=np.einsum('nij,nj->ni',r[ag],a[valid])
    cumul=np.vstack([np.zeros(3),np.cumsum(z,axis=0)])
    ticks=np.r_[float(start),t[t>start]]
    right=np.searchsorted(ar,ticks,side='right')
    left=np.searchsorted(ar,ticks-2.,side='right')
    up=_unit(cumul[right]-cumul[left])
    gidx=np.searchsorted(gr,ticks,side='right')-1
    if right[0]<2 or gidx[0]<0 or np.linalg.norm(up[0])<.9:
        raise ValueError('Insufficient measurements at registration')
    # Reject missing accelerometer windows; propagate the previous gravity.
    missing=(right-left<2)|(np.linalg.norm(up,axis=1)<.9)
    up=up[np.maximum.accumulate(np.where(~missing,np.arange(len(ticks)),0))]
    return t,ticks,gidx,r,up


def _project(ray,up,up0,side):
    # Parallel transport from current up to registration up by the shortest
    # tilt rotation. This removes slow roll/pitch drift without imposing yaw.
    v=np.cross(up,up0)
    a=np.cross(v,ray)
    aligned=ray+a+np.cross(v,a)/np.maximum(1.+up@up0,1.e-7)[:,None]
    return aligned@side+1j*(aligned@np.cross(up0,side))


def estimate(acc,gyro,t,start):
    """Return one complex bearing per tick using only packets received by that tick."""
    t,ticks,j,r,up=_motion(acc,gyro,t,start)
    front=-r[j,:,2]
    side=np.cross(front[0],up[0])
    if np.linalg.norm(side)<.05:
        # An exactly vertical optical axis has no heading. In that singular
        # situation the phone's top edge supplies the initial forward axis.
        side=np.cross(r[j[0],:,1],up[0])
    side=_unit(side)
    v=_project(front,up,up[0],side)
    top=_project(r[j,:,1],up,up[0],side)
    v=np.where(abs(v)<.20,top,v)
    v=v/np.maximum(abs(v),1.e-12)
    v[0]=1j
    mid=v[1:]+v[:-1]
    out=np.full(len(t),1j,dtype=complex)
    out[t>start]=np.where(abs(mid)>.01,mid/np.maximum(abs(mid),1.e-12),v[1:])
    return out
