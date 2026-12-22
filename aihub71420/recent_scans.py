"""Per-scan multilateration-free temporal radio matching. No validation labels here."""
import numpy as np
from .transfer_data import attributes,current_ticks


def ranked(ev,t,keys,atlas,models):
    indices,sel=current_ticks(t,ev.t)
    if not len(indices):
        return indices,None
    input_signal=ev.signal(keys).take(sel)
    blocks=[]
    for sl,cos,loc,x in attributes(atlas,input_signal):
        raw=x.reshape(-1,x.shape[-1])
        xai=models['eulji'].predict(raw)
        for_model=np.column_stack([raw,xai])
        pred=[models['local'].predict(raw),models['augmented'].predict(for_model)]
        # All independent callbacks, same references across models.
        packet=np.zeros((2,len(cos),4,7),dtype=float)
        for k,y in enumerate(pred):
            q=np.where(cos>0,y.reshape(cos.shape).clip(0.,1.),0.)
            weight=q*q
            keep=np.argsort(-weight,axis=1,kind='stable')[:,:4]
            i=np.arange(len(cos))[:,None]
            chosen=weight[i,keep]
            n=keep.shape[1]
            packet[k,:,:n,:3]=loc[i,keep]
            packet[k,:,:n,3]=chosen/weight.sum(1,keepdims=True).clip(1.e-8)
            packet[k,:,:n,4]=q[i,keep]
            packet[k,:,:n,5]=cos[i,keep]
            packet[k,:,:n,6]=x[i,keep,2]
        blocks.append(packet)
    return indices,np.concatenate(blocks,axis=1)


def clusters(events,ticks,travel):
    """Top four points of each of six callbacks, to a maximum history of 16 s."""
    n=len(ticks)
    j=np.arange(n)[:,None]-np.arange(6)
    k=j.clip(0)
    age=(ticks[:,None]-ticks[k])*.5
    ok=(j>=0)&(age<=16.)
    change=travel[ticks,None]-travel[ticks[k]]
    h=events[k]
    f=h[...,0].reshape(n,-1)
    z=(h[...,1]+1j*h[...,2]+change[...,None]).reshape(n,-1)
    score=h[...,4]
    strength=h[...,3]*np.maximum(score,.03)**.5
    w=(strength*(ok*np.exp(-age/7.))[:,:,None]).reshape(n,-1)
    w/=w.sum(1,keepdims=True).clip(1.e-9)
    kernel=np.exp(-.5*(abs(z[:,:,None]-z[:,None,:])/3.5)**2)*(f[:,:,None]==f[:,None,:])
    support=np.einsum('ijk,ik->ij',kernel,w)
    row=np.arange(n)
    peak=np.where(w>0,support,-1.).argmax(1)
    mass=support[row,peak]
    mode=f[row,peak]
    localk=kernel[row,peak]
    wt=localk*w
    wt/=mass[:,None].clip(1.e-9)
    point=(wt*z).sum(1)
    diff=abs(z-point[:,None])
    votes=((f==mode[:,None])&(diff<=4.)&(w>0)).reshape(n,6,4)
    # Temporal and match quality features only. No absolute position, floor, AP ID or time.
    strong=(votes& (score>=.12)).any(2)
    same=f==mode[:,None]
    def mean(a):return (wt*a.reshape(n,-1)).sum(1)
    competing=np.where((~same)|(diff>6.),support,0.).max(1)
    age_w=(wt.reshape(n,6,4).sum(2)*age).sum(1)
    latest=events[:,0]
    recent_score=np.where(ok,score[:,:,0],0.)
    peak_current=latest[:,1]+1j*latest[:,2]
    x=np.column_stack([mass,mass-competing,(same*w).sum(1),votes.any(2).sum(1),
        strong.sum(1),ok.sum(1),mean(score),mean(h[...,5]),mean(np.log1p(h[...,6])),
        (wt*diff).sum(1),age_w,abs(peak_current-point),latest[:,0]==mode,
        latest[:,3],latest[:,4],latest[:,5],np.log1p(latest[:,6]),
        recent_score.sum(1)/ok.sum(1).clip(1),
        (w*localk*(diff<2.)).sum(1),wt[:,:4].sum(1),age[:,1].clip(0,20),
        (abs(change)*ok).sum(1)/ok.sum(1).clip(1)])
    # No fix for a disconnected query. Real votes from past scans may still coast.
    valid=(mass>0)&(events[:,:,3].sum(1)>0)
    return point,mode,x,valid


def features(events,ticks,v):
    n=len(v)
    if events is None or not len(ticks):
        return np.zeros(n,complex),np.full(n,np.nan),np.zeros((n,25)),np.zeros(n,bool)
    if np.any(np.diff(ticks)<=0) or ticks[0]<0 or ticks[-1]>=n:
        raise ValueError('Only distinct receipt times inside the walk')
    travel=np.cumsum(v)
    loc,level,x,valid=clusters(events,ticks,travel)
    j=np.arange(n)
    # A missing observation is not another endorsement.
    k=ticks.searchsorted(j,side='right')-1
    ix=k.clip(0)
    dt=j-ticks[ix]
    delta=travel-travel[ticks[ix]]
    pos=loc[ix]+delta
    dist=np.cumsum(abs(v))
    walked=dist-dist[ticks[ix]]
    good=(k>=0)&(dt<=10)&valid[ix]
    a=np.column_stack((x[ix],dt*.5,abs(delta),walked))
    return np.where(good,pos,0j),np.where(good,level[ix],np.nan),np.where(good[:,None],a,0.),good


def infer(ev,t,v,registry,models,trust):
    tick,blocks=ranked(ev,t,*registry,models)
    out={}
    for k,key in enumerate(('local','augmented')):
        z,f,x,good=features(None if blocks is None else blocks[k],tick,v)
        probability=np.zeros(len(v))
        if good.any():
            probability[good]=trust[key].predict_proba(x[good])[:,1]
        out[key]=(z,f,probability,good)
    return out
