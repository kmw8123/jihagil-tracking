"""Causal phone IMU encoder. No access to labels, device ID, map, destination or future samples."""
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit

HZ=50
DT=.5
N=int(HZ*DT)
norm=lambda x: np.linalg.norm(x,axis=-1)
def at(channel,t,ttl):
    if not len(channel):return np.zeros((*t.shape,channel.shape[1]-1)),np.zeros(t.shape,bool)
    j=np.searchsorted(channel[:,0],t,side="right")-1
    valid=(j>=0)&(t-channel[j,0]<=ttl)
    return np.where(valid[...,None],channel[j,1:],0.),valid

def median_pressure(p,t):
    grid=np.atleast_1d(t)[:,None]-np.arange(12)[None,:]*.2
    values,ok=at(p,grid,1.2)
    # Missing barometer values stay missing. No future samples or backfilling.
    out=np.full(len(grid),np.nan)
    good=ok.any(1)
    out[good]=np.nanmedian(np.where(ok[good],values[good,:,0],np.nan),axis=1)
    return out

def encode(raw,t0):
    a,g,p=raw["ACCE"],raw["GYRO"],raw["PRES"]
    end=max((c[-1,0] for c in raw.values() if len(c)),default=t0)
    t=t0+np.arange(1,int(np.floor((end-t0)/DT))+1)*DT
    if not len(t):raise ValueError('No sensor data after starting reference')
    q=t[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ
    pre=t0-np.arange(3*N-1,-1,-1)/HZ
    grid=np.r_[pre,q.ravel()]
    acc,va=at(a,grid,.16)
    gyr,vg=at(g,grid,.16)
    good=va&vg
    # gravity-aligned yaw rate of projected screen top. Fall back near vertical.
    k=1-np.exp(-1/(HZ*.35))
    gravity=lfilter([k],[1,k-1],acc,axis=0)
    up=gravity/np.maximum(.01,norm(gravity)[:,None])
    vertical=(acc*up).sum(1)
    rot=(gyr*up).sum(1)
    cos=up[:,1]
    rate=np.where(np.abs(cos)<.85,(rot-cos*gyr[:,1])/np.maximum(.25,1-cos*cos),rot)
    rate=np.where(good,np.clip(rate,-4,4),0)
    turn=rate[3*N:].reshape(-1,N).sum(1)/HZ
    valid=good[3*N:].reshape(-1,N).mean(1)>.7
    u=np.stack([norm(acc)-9.80665,vertical-9.80665,norm(acc-up*vertical[:,None]),
        norm(gyr),rot,norm(gyr-up*rot[:,None]),norm(np.diff(acc,axis=0,prepend=acc[:1]))],axis=1)
    u[~good]=0
    u=np.sign(u)*np.log1p(np.abs(u))
    windows=np.lib.stride_tricks.sliding_window_view(u,4*N,axis=0)[::N]
    fs=[]
    for width in [2*N,4*N]:
        v=windows[:,:,-width:]
        m=v.mean(2)
        sd=v.std(2)
        fs.extend([m,sd,np.max(np.abs(v),axis=2),np.mean(np.abs(np.diff(v,axis=2)),axis=2)])
        z=v[:,:3]-m[:,:3,None]
        for lag in [13,20,25,30,35]:
            fs.append((z[:,:,:-lag]*z[:,:,lag:]).mean(2)/(.002+sd[:,:3]**2))
    pressure=median_pressure(p,np.r_[t0,t])
    rise=np.zeros(len(t))
    ok=np.isfinite(pressure)
    height=np.zeros_like(pressure)
    height[ok]=-8434.5*np.log(pressure[ok]/1000)
    for lag in [4,10]:
        h=height[1:]
        prev=np.maximum(np.arange(1,len(height))-lag,0)
        rise=np.where(ok[1:]&ok[prev],abs(h-height[prev]),0)
        fs.append(np.minimum(4,rise[:,None]))
    return dict(t=t,X=np.column_stack(fs),turn=turn,valid=valid,p=pressure)

def predict(obs,model):
    x=np.clip((obs["X"]-model["mean"])/model["std"],-5,5)
    h=np.tanh(x@model["W"]+model["b"])
    out=3*expit(h@model["v"]+model["c"])
    return np.where(obs["valid"],out,0)
