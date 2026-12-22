"""Align relative gyroscope motion with a bank of possible headings. No record identifiers."""
import numpy as np
from slot_signal.orbit import centers,turn
from heading_rescue.gap import bridge
from aihub71420.glide import cap

ANGLES=np.exp(2j*np.pi*np.arange(24)/24.)
LAGS=np.arange(0,41,2)


def shifted(v,z,ok,start):
    """Endpoint votes after translating each past observation by the intervening steps."""
    if not len(v) or any(a.shape!=v.shape for a in (z,ok,start)) or not np.isfinite(v).all():
        raise ValueError('Incomplete step stream')
    t=np.arange(len(v))
    if (start<0).any() or (start>t).any() or np.any(np.diff(start)<0):
        raise ValueError('Invalid floor start')
    idx=(t[:,None]-LAGS).clip(0)
    use=ok[idx]&(t[:,None]-LAGS>=start[:,None])
    arc=np.cumsum(v)
    trail=arc[:,None]-arc[idx]
    delta=trail[:,None]*ANGLES[None,:,None]
    votes=np.where(use,z[idx],0j)[:,None]+delta
    weight=use[:,None]*np.exp(-LAGS/23.)
    w=weight
    for scale in (8.,5.,3.):
        avg=(votes*w).sum(2)/w.sum(2).clip(min=1.e-9)
        dist=abs(votes-avg[:,:,None])
        w=weight/(1.+(dist/scale)**2)
    # One impossible radio turn must not invalidate all bearings.
    loss=(weight*np.log1p((dist/3.5)**2)).sum(2)
    local=w*np.exp(-LAGS/18.)
    pos=(votes*local).sum(2)/local.sum(2).clip(min=1.e-9)
    eligible=(use.sum(1)>=3)&use[:,:8].any(1)
    moved=np.max(np.where(use,abs(trail),0.),axis=1)
    return pos,loss,delta[:,:,::3],use[:,::3],eligible,moved


def penalty(layers,f,pos,delta,eligible):
    p=np.zeros(pos.shape)
    for k,layer in layers.items():
        i=np.flatnonzero(f==k)
        if len(i):
            path=pos[i,:,None]-delta[i]
            raw,support,_,ok=layer.at(path)
            dist=np.minimum(abs(path-raw),2.)+.35*np.minimum(abs(path-support),3.)
            # Outside the raster extent is unknown, not perfect agreement.
            w=eligible[i,None,:]
            score=(w*np.where(ok,dist,1.5)).sum(2)/np.maximum(w.sum(2),1)
            p[i]=score
    return p


def merge(pos,loss,eligible,moved):
    post=np.exp(-1.5*(loss-loss.min(1,keepdims=True)))
    post/=post.sum(1,keepdims=True)
    center=(pos*post).sum(1)
    spread=np.sqrt((post*abs(pos-center[:,None])**2).sum(1))
    direction=(post*ANGLES).sum(1)
    reliable=eligible&(spread<3.5)&((abs(direction)>.48)|(moved<2.))
    return center,reliable,direction


def infer(f,arc,pts,p,layers):
    path=np.c_[np.zeros((len(f),2)),f]
    z,ok,start=centers(path,np.zeros_like(arc),pts,p)
    delta=turn(arc,z,ok,start)
    target,ready,_=centers(path,delta,pts,p)
    held,take,old=bridge(target,ready,delta,arc,start)
    pos,loss,d,observed,eligible,moved=shifted(arc,z,ok,start)
    score=penalty(layers,f,pos,d,observed)
    out={'hold':(held,take,old)}
    for k,cost in [('relative',loss),('floorplan',loss+1.5*score)]:
        fix,good,r=merge(pos,cost,eligible,moved)
        v=arc*r
        out[k]=(np.where(good,fix,held),take|good,np.where(good,v,old))
    return out


def show(initial,f,proposal):
    z,take,delta=proposal
    out=np.empty((len(f),3))
    pos=initial
    for i in range(len(f)):
        if i and take[i]:
            # One shared controller for all forced-outage estimates.
            predicted=pos+delta[i]
            pos+=cap(predicted-pos+.42*(z[i]-predicted),1.5)
        out[i]=pos.real,pos.imag,f[i]
    return out


def natural(s,mask,proposal,held):
    out=s.copy()
    pos=None
    for i,row in enumerate(s):
        target=complex(*row[:2])
        if mask[i] and proposal[1][i] and (not held[1][i] or abs(proposal[0][i]-held[0][i])>.01):
            target+=.65*cap(proposal[0][i]-target,8.)
        pos=complex(*row[:2]) if pos is None else pos+cap(target-pos,1.5)
        out[i,:2]=pos.real,pos.imag
    return out
