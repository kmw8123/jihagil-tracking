"""Map-scored attitude correction. No position or yaw labels after the first fix."""
import numpy as np
from .features import observe
from .train import predict
from indoor24.localize import field
from indoor24.train import speed

def align(offset,origin,meta,spread):
    dist,reference=field(meta['site'],meta['floor'])
    tr=offset[:,None]
    angles=np.deg2rad(np.arange(-40.,41.,2.))
    scales=1+np.arange(-3,4)*.06
    rot=(np.exp(1j*angles)*scales[:,None]).ravel()
    bias=-.5*((np.angle(rot)/np.deg2rad(spread))**2+((abs(rot)-1.)/.091)**2)
    pos=(origin+tr*rot-reference)*2.
    x=np.rint(pos.real).astype(int);y=np.rint(pos.imag).astype(int)
    i=np.clip(x,0,dist.shape[0]-1);j=np.clip(y,0,dist.shape[1]-1)
    gap=dist[i,j]+.5*np.hypot(x-i,y-j)
    weight=np.minimum(1.,2*abs(np.diff(offset,prepend=0.)))[:,None]
    cost=np.minimum(2.5,np.log1p((gap/1.35)**2))*weight
    belief=bias-.70*np.cumsum(cost,axis=0)
    w=np.exp(belief-belief.max(1,keepdims=True))
    return origin+offset*((w@rot)/w.sum(1))

def estimate(o,a,anchor,meta,net,base):
    xx,az,confidence=observe(a,o)
    origin=complex(*anchor)
    delta=np.where(o['valid'],.5*predict(xx,net),0.)
    inertial=.5*np.where(o['valid'],speed(o['X'],base),0)
    raw=np.cumsum(inertial*az)
    learned=np.cumsum(delta*az)
    gyro=np.exp(1j*(np.cumsum(o['turn'])-.5*o['turn']))
    paths={'magnetic':origin+raw,'neural':origin+learned}
    # Compass smooths long-term gyro bias, gyroscope preserves fast turns.
    # A separate relative-only track is robust to short local magnetic anomalies.
    ref=az*gyro.conj()
    a0=np.cumsum(ref*confidence)
    offset=np.cumsum(delta*gyro)*np.exp(1j*np.angle(a0))
    paths['relative']=origin+offset
    for name,pos in [('direct',learned),('relative',offset),('fused',.5*(learned+offset))]:
        for spread in (8,18):
            paths[name+str(spread)]=align(pos,origin,meta,spread)
    reliable=np.cumsum(confidence>.1)>0
    return {k:np.where(reliable,v,complex(np.nan,np.nan)) for k,v in paths.items()}
