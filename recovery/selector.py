"""Cross-trajectory selector. Only past sensor measurements and two causal tracks are visible."""
import numpy as np
from scipy.spatial import cKDTree
from .beam import locate,state
from .service import infer
from tracking.source import ROOT
import json

def rolling(array,steps):
    sums=np.r_[0.,np.cumsum(array)]
    ix=np.arange(1,len(sums))
    return sums[ix]-sums[np.maximum(ix-steps,0)]

def penalties(traj,geo,s):
    gps=s['gps']
    p=traj[:,0]+1j*traj[:,1]
    include=np.isfinite(gps[:,2])&(gps[:,2]<50.)
    distances=abs(p-(gps[:,0]+1j*gps[:,1]))
    error=np.where(include,distances/np.maximum(7.,gps[:,2]),0.)
    # Four-second decimation reduces influence of clustered GNSS callbacks.
    fresh=np.zeros(len(p),bool);idx=-10
    for i in np.flatnonzero(include):
        if i-idx>=8:fresh[i]=True;idx=i
    positioning=rolling(np.log1p(error**2)*fresh,100)/np.maximum(3,rolling(fresh,100))
    # Compare local shape independently of an unknown global heading.
    path=np.cumsum(s['delta'])
    shape=0.
    for lag in (8,24,56):
        prev=np.maximum(0,np.arange(len(p))-lag)
        residual=abs(abs(p-p[prev])-abs(path-path[prev]))
        shape=shape+np.log1p((residual/(1.+.09*lag))**2)
    shape=rolling(shape,64)/np.minimum(np.arange(len(p))+1,64)/3
    heights=geo.get('heights',geo['levels']*geo['height'])
    alt=np.interp(traj[:,2],geo['levels'],heights)
    gap,_=cKDTree(geo['xyz']*[1,1,2]).query(np.c_[traj[:,:2],alt*2])
    support=rolling(np.log1p((gap/4)**2),50)/np.minimum(np.arange(len(p))+1,50)
    return 1.8*positioning+.45*shape+.20*support

def hybrid(raw,o,start,geo,model):
    w=json.loads((ROOT/'floors/linear_2022.json').read_text())
    a=infer(raw,o,start,geo,model)
    s=state(raw,start,o,geo,model,w)
    s['level']=a[:,2].copy()
    b=locate(s,geo)
    ca=penalties(a,geo,s)
    cb=penalties(b,geo,s)
    output=a.copy()
    alternative=False;switches=0
    for i,(left,right) in enumerate(zip(ca,cb)):
        if i>12 and (left-right)*(-1 if alternative else 1)>.32:
            alternative=not alternative
            switches+=1
        if alternative:output[i]=b[i]
    return dict(pf=a,registration=b,hybrid=output),switches
