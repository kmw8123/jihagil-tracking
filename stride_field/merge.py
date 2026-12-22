"""Map the distance-indexed magnetic matches back onto a causal display."""
import numpy as np
from aihub71420.glide import glide

HISTORY=np.array([0,2,4,6,8,12,16])
ARMS=('route','session','combined','fixed')


def per_frame(data,arm):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    z=data['z']
    w=data[arm] if arm!='combined' else np.sqrt(data['route']*data['session'])
    if (z.shape!=w.shape or np.any(w<0.) or np.any(w>1.) or not np.isfinite(w).all()
            or not np.isfinite(z).all()):
        raise ValueError('Malformed lookup')
    kernel=np.exp(-.5*(abs(z[:,:,None]-z[:,None,:])/3.)**2)
    weights=w**2
    votes=(kernel*weights[:,None]).sum(2)
    j=np.where(w>0.,votes,-1.).argmax(1)
    i=np.arange(len(z))
    support=weights*kernel[i,j]
    total=support.sum(1)
    mass=total/weights.sum(1).clip(1.e-9)
    point=(z*support).sum(1)/total.clip(1.e-9)
    strength=(support*w).sum(1)/total.clip(1.e-9)
    return point,mass*strength


def align(data,arm):
    """Transport seven older matches across at most 8 seconds on one floor."""
    point,s=per_frame(data,arm)
    v=data['v']
    f=data['level']
    t=np.arange(len(v))
    first=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],t,0))
    j=t[:,None]-HISTORY
    valid=(j>=first[:,None])&(s[j.clip(0)]>0.)&np.isfinite(f[:,None])
    j=j.clip(0)
    cum=np.cumsum(v)
    z=point[j]+cum[:,None]-cum[j]
    # Each re-indexed match is correlated with its neighbours. Require agreement
    # at separated times but never interpret their product as a probability.
    w=s[j]*valid*np.exp(-HISTORY/16.)
    kernel=np.exp(-.5*(abs(z[:,:,None]-z[:,None,:])/3.5)**2)
    support=(kernel*w[:,None]).sum(2)
    i=np.arange(len(t))
    best=np.where(w>0,support,-1.).argmax(1)
    weight=kernel[i,best]*w
    total=weight.sum(1)
    m=(z*weight).sum(1)/total.clip(1.e-9)
    quality=(s[j]*weight).sum(1)/total.clip(1.e-9)
    purity=total/w.sum(1).clip(1.e-9)
    agree=valid&(abs(z-m[:,None])<4.)&(s[j]>.04)
    available=(agree.sum(1)>=3)&agree[:,:3].any(1)&agree[:,2:].any(1)
    return dict(position=m,confidence=quality*purity,ok=available,level=f)


def proposal(w,a):
    s=w['screen']
    base=s[:,0]+1j*s[:,1]
    # If the no-radio floor and navigation floor disagree, never shift the display.
    ok=(a['ok']&(s[:,2]==a['level'])&(w['level']==s[:,2])&~w['take']
        &np.isfinite(s).all(1)&np.isfinite(w['goal']))
    residual=a['position']-base
    dist=abs(residual)
    # Large disagreement requires stronger field support. No signal is never evidence.
    gain=((a['confidence']-.20)/.40).clip(0.,1.)
    gain*=np.where(dist<=6.,.55,.75)
    gain*=np.clip((22.-dist)/10.,0.,1.)
    delta=residual*np.minimum(gain,7./dist.clip(.01))
    return np.where(ok,delta,0j)


def display(w,a):
    z=w['screen'][:,0]+1j*w['screen'][:,1]
    delta=proposal(w,a)
    return glide(w,z+delta,np.where(abs(delta)>1.e-6,.34,0.))
