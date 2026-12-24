"""Build training-only radio reference clouds, and local evidence for each observed scan."""
from collections import Counter
import numpy as np
from slot_signal.features import events,dictionary
from sequence_match.samples import anchors
from . import check,packets

K=16
WIDTH=24


def survey(w):
    """Extend a mark by at most eight seconds, use reliable bridges when possible."""
    a=anchors(w)
    y=w['mark']
    t=w['t']
    k=t.searchsorted(y[:,0],side='right')
    j=y[:,0].searchsorted(t).clip(1,len(y)-1)
    j-=(abs(t-y[j-1,0])<abs(t-y[j,0]))
    d=abs(t-y[j,0])
    v=np.cumsum(np.r_[0j,w['v']])
    b=w['z'][j]+(v[1:]-v[k[j]])
    f=y[j,3]
    ok=(d<=1.25)|((d<=8.)&(f==w['f']))
    bridge=a['ok']&(a['error']<=2.5)
    q=np.where(bridge,a['error'],d*.5)
    return dict(z=np.where(bridge,a['z'],b),f=np.where(bridge,a['floor'],f),
                ok=(bridge|ok)&(t<=y[-1,0]+.05),error=q)


def scans(a,t,keys,kind,mode):
    if mode=='sparse':
        a=packets.sparse(a,t[0]-.5)
    mask=a['kind']==kind
    signal=events({k:x[mask] for k,x in a.items()},t,keys)
    # Each event must have multiple fresh slots, not a held value.
    valid=(signal>=7.).sum(1)>=2
    if kind:
        latest=signal.copy()
        for i in (1,2):
            np.maximum(latest[i:],signal[:-i]*(.96**i),out=latest[i:])
        signal=latest
        valid&=np.arange(len(t))%2==0
    return np.flatnonzero(valid),signal[valid].astype(float)


def norm(x):
    a=np.maximum(0.,x-4.)**1.35
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1.e-8)


def fields(rows):
    slots=dictionary([w['packet'] for w in rows])
    types={}
    for row in rows:
        w=row['packet']
        for k in (0,1):
            for j in np.unique(w['source'][w['kind']==k]):
                types[j]=k
    return [np.asarray([j for j in slots if types[j]==kind],int) for kind in (0,1)]


class Bank:
    def __init__(self,rows):
        info=[survey(w) for w in rows]
        self.data=[]
        for kind,keys in enumerate(fields(rows)):
            if not len(keys):
                continue
            parts=[]
            for j,(w,labels) in enumerate(zip(rows,info,strict=True)):
                t,signal=scans(w['packet'],w['t'],keys,kind,'full')
                ok=labels['ok'][t]
                i=t[ok]
                if len(i):
                    parts.append((signal[ok],labels['z'][i],labels['f'][i],labels['error'][i],np.full(len(i),j)))
            if not parts:
                continue
            raw,z,level,gap,ref=[np.concatenate(a) for a in zip(*parts,strict=True)]
            if len(z)>=K:
                self.data.append((kind,keys,raw,z,level,gap,ref,np.ascontiguousarray(norm(raw).T)))

    def candidates(self,a,t,mode,mask=None):
        check(mode in ('sparse','full'),'Wrong RF mode')
        for kind,keys,raw,z,level,gap,ref,table in self.data:
            if kind and mode=='sparse':
                continue
            ticks,values=scans(a,t,keys,kind,mode)
            if mask is not None:
                use=mask[ticks]
                ticks,values=ticks[use],values[use]
            for begin in range(0,len(ticks),128):
                pick=ticks[begin:begin+128]
                obs=values[begin:begin+128]
                score=np.round(norm(obs)@table,decimals=6)
                ids=np.argpartition(-score,K-1,axis=1)[:,:K]
                quality=np.take_along_axis(score,ids,axis=1)
                order=np.argsort(-quality,axis=1,kind='stable')
                ids=np.take_along_axis(ids,order,axis=1)
                sim=np.take_along_axis(quality,order,axis=1)
                out=features(obs,raw[ids],sim,z[ids],level[ids],gap[ids],ref[ids],kind)
                yield pick,kind,z[ids],level[ids],out,sim


def features(obs,refs,sim,z,level,gap,walk,kind):
    # Invariant to signal identity, location, time, building and absolute level numbering.
    a=obs[:,None,:]
    b=refs
    both=(a>6.)&(b>6.)
    weight=both.sum(-1)
    count=np.maximum(1,weight)
    d=a-b
    center=(d*both).sum(-1)/count
    spread=np.sqrt((((d-center[:,:,None])**2)*both).sum(-1)/count)
    shared=(a*b).sum(-1)
    near=abs(z[:,:,None]-z[:,None,:])
    same=level[:,:,None]==level[:,None,:]
    other=walk[:,:,None]!=walk[:,None,:]
    q=np.exp(28.*(sim-sim[:,:1]))
    q=q/np.maximum(q.sum(1,keepdims=True),1.e-8)
    chan=np.maximum(a,b)
    rows=[sim,sim-sim[:,:1],sim[:,:1]-sim[:,-1:],weight,
          weight/np.maximum(1,(chan>6.).sum(-1)),center,abs(center),spread,
          (a>6.).sum(-1),(b>6.).sum(-1),a.max(-1),b.max(-1),shared/1000.,
          (np.abs(d)*both).sum(-1)/count,np.sqrt(np.mean(d*d,axis=-1)),gap,
          np.full_like(gap,kind),np.clip(abs(z-z[:,:1]),0.,30.),level==level[:,:1]]
    for mask in (same,same&(near<=3.),same&(near<=7.),same&other&(near<=5.)):
        rows.append(np.sum(q[:,None,:]*mask,axis=-1))
    rows.append(np.sum(np.minimum(40.,near)*q[:,None,:],axis=-1))
    x=np.stack(np.broadcast_arrays(*rows),axis=-1)
    check(x.shape==(*z.shape,WIDTH) and np.isfinite(x).all(),'Unstable signal features')
    return x
