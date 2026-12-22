"""Causal bias correction for tracking.attitude.propagate in radians per DT.
No reference positions, device identities, map, speed network or timestamps as features.
"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import lfilter
from tracking.motion import HZ,N,DT,norm,at
from tracking.attitude import propagate,integrate

NAMES=['constant','bias_x','bias_y','bias_z','yaw_gain','tilt_term',
       'quiet_turn','quiet_bias']
WEIGHTS=Path(__file__).with_name('weights.json')

def basis(raw,start_t,obs):
    # Match the deployed 50 Hz grid, including its 1.5 seconds of warm-up.
    imu={k:raw[k] for k in ('ACCE','GYRO')}
    t=obs['t']
    turn=propagate(imu,start_t,t)
    grid=np.r_[start_t-np.arange(3*N-1,-1,-1)/HZ,
               (t[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ).ravel()]
    a,va=at(imu['ACCE'],grid,.16)
    g,vg=at(imu['GYRO'],grid,.16)
    valid=va&vg
    R=integrate(g)
    alpha=1-np.exp(-1/HZ)
    u=lfilter([alpha],[1,alpha-1],(R@a[...,None])[...,0],axis=0)
    u/=np.maximum(.01,norm(u)[:,None])
    up=(R.transpose(0,2,1)@u[...,None])[...,0]
    c=up[:,1]
    # Jacobian of horizontal yaw rate wrt a constant body-axis gyro offset.
    plane=(up-c[:,None]*[0,1,0])/np.maximum(.15,1-c*c)[:,None]
    proj=np.where((abs(c)<.92)[:,None],plane,up)
    proj[~valid]=0
    avg=lambda v:v.reshape((-1,N)+v.shape[1:]).mean(1)
    ok=avg(valid)>.7
    geom=avg(proj)
    nominal=avg((up*g).sum(1)*valid)*DT
    quiet=(avg(valid)>.99)&(avg(norm(g))<.045)&(
        norm(a).reshape(-1,N).std(1)<.09)&(abs(avg(norm(a))-9.80665)<.4)
    # Shrink measurements from very short stops, preserving causal accumulation.
    samples=avg(g)*quiet[:,None]
    bias=np.cumsum(samples,axis=0)/(np.cumsum(quiet)[:,None]+8.)
    bias=np.clip(bias,-.01,.01)
    offset=(geom*bias).sum(1)
    sl=slice(3,None)
    X=np.column_stack((np.full(len(turn),.002*DT),.002*DT*geom[sl],
        .015*turn,.08*(nominal[sl]-turn),-turn*quiet[sl],-offset[sl]*DT))
    X[~ok[sl]]=0
    if X.shape!=(len(turn),len(NAMES)) or not np.isfinite(X).all():
        raise ValueError('Unexpected azimuth feature shape')
    return turn,X

def adjust(turn,X,coeff):
    limit=.006*DT+.05*np.abs(turn)
    return turn+np.clip(X@np.asarray(coeff,dtype=float),-limit,limit)

def corrected(raw,start_t,obs,*,experimental=False):
    """Return one signed yaw increment per half second. Defaults to validation decision."""
    w=json.loads(WEIGHTS.read_text(encoding='utf8'))
    if w['names']!=NAMES:raise ValueError('Azimuth feature order changed')
    if not w['enabled'] and not experimental:
        return propagate(raw,start_t,obs['t'])
    return adjust(*basis(raw,start_t,obs),w['coeff'])
