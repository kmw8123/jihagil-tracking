"""Transport position and heading evidence to the present without using future frames."""
import numpy as np
from stride_field.merge import per_frame,HISTORY,align


def course(data,point):
    # Only matches near the leading spatial mode can vote on its angular correction.
    dist=abs(data['z']-point[:,None])
    votes=np.exp(-.5*(dist/3.)**2)*data['route']**2
    r=(data['turn']*votes).sum(1)/votes.sum(1).clip(1.e-9)
    strength=np.clip((abs(r)-.72)/.20,0.,1.)
    # The map course was also estimated by IMU. Avoid aligning to the opposite direction.
    angle=np.angle(r)
    strength*=np.clip((np.pi*.5-abs(angle))/(np.pi/6.),0.,1.)
    return np.exp(1j*.80*strength*angle)


def corrected(data):
    point,s=per_frame(data,'route')
    f=data['level']
    correction=course(data,point)
    t=np.arange(len(f))
    first=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],t,0))
    j=t[:,None]-HISTORY
    valid=(j>=first[:,None])&(s[j.clip(0)]>0.)&np.isfinite(f[:,None])
    j=j.clip(0)
    cum=np.cumsum(data['v'])
    z=point[j]+(cum[:,None]-cum[j])*correction[j]
    w=s[j]*valid*np.exp(-HISTORY/16.)
    kernel=np.exp(-.5*(abs(z[:,:,None]-z[:,None,:])/3.5)**2)
    support=(kernel*w[:,None]).sum(2)
    best=np.where(w>0,support,-1.).argmax(1)
    weight=kernel[t,best]*w
    total=weight.sum(1)
    m=(z*weight).sum(1)/total.clip(1.e-9)
    quality=(s[j]*weight).sum(1)/total.clip(1.e-9)
    purity=total/w.sum(1).clip(1.e-9)
    agree=valid&(abs(z-m[:,None])<4.)&(s[j]>.04)
    available=(agree.sum(1)>=3)&agree[:,:3].any(1)&agree[:,2:].any(1)
    return dict(position=m,confidence=quality*purity,ok=available,level=f)


def combine(a,b):
    """Use both retrievers as correlated views. Never multiply their confidences."""
    if not np.array_equal(a['level'],b['level'],equal_nan=True):
        raise ValueError('Different floor histories')
    wa=np.where(a['ok'],a['confidence'],0.)
    wb=np.where(b['ok'],b['confidence'],0.)
    both=(wa>0.)&(wb>0.)&(abs(a['position']-b['position'])<3.)
    # A disagreement requires a score margin to adopt the new proposal.
    take=(wb>wa+.10)|(wa==0.)
    pa=a['position']
    pb=b['position']
    mean=(wa*pa+wb*pb)/(wa+wb).clip(1.e-8)
    z=np.where(both,mean,np.where(take,pb,pa))
    score=np.where(both,np.maximum(wa,wb),np.where(take,wb,wa))
    return dict(position=z,confidence=score,ok=score>0.,level=a['level'])


def alternatives(old,new):
    a=align(old,'route')
    b=align(new,'route')
    c=corrected(new)
    return dict(absolute=a,relative=b,rotated=c,fused=combine(a,c))
