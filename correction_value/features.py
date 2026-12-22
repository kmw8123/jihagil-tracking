"""Causal alternatives to the incumbent, in the current inertial reference frame."""
import numpy as np
from track_pool.pool import inputs

LAGS=np.arange(0,17,2)
K=7


def prepare(w,a,b):
    s=w['screen']
    f=s[:,2]
    bad=w['take']|~np.isfinite(s).all(1)|(w['level']!=f)
    data=inputs(w['active'],f,bad,w['fix'],a,b)
    data['screen']=np.where(bad,0j,s[:,0]+1j*s[:,1])
    return data


def choices(data,t):
    if t.ndim!=1 or not len(t) or t.min()<0 or t.max()>=len(data['ok']):
        raise ValueError('Bad query clock')
    j=t[:,None]-np.arange(17)
    live=(j>=data['start'][t,None])&data['ok'][t,None]
    j=j.clip(0)
    d=data['move'][t,None]-data['move'][j]
    v=np.where(live,d,0j)
    incumbent=data['screen'][t,None]
    past=np.where(live,data['screen'][j]+v,incumbent)
    rf=data['fix'][j]+v
    q=data['q'][j]*live
    mag=data['m'][j[:,LAGS]]+v[:,LAGS,None]
    w=data['weight'][j[:,LAGS]]*live[:,LAGS,None]
    row=np.arange(len(t))

    def peak(points,weight):
        p=points.reshape(len(t),-1)
        a=weight.reshape(len(t),-1)
        best=a.argmax(1)
        return p[row,best],a[row,best]

    # Each peak is an alternative, not an independent measurement.
    recent,r=peak(mag[:,1:4],w[:,1:4])
    older,o=peak(mag[:,4:],w[:,4:])
    radio,u=peak(rf,q)
    z=np.c_[mag[:,0,:2],recent,older,radio,past[:,6],past[:,16]]
    strength=np.c_[w[:,0,:2],r,o,u,live[:,6],live[:,16]]
    ok=(strength>0.)&(np.round(abs(z-incumbent),6)>=1.)
    for i in range(1,K):
        ok[:,i]&=~((np.round(abs(z[:,i,None]-z[:,:i]),6)<1.5)&ok[:,:i]).any(1)
    z=np.where(ok,z,incumbent)
    features=[abs(z-incumbent),strength,*[np.broadcast_to(np.arange(K)==i,z.shape)
                                         for i in range(K)]]
    for lag in (2,6,16):
        move=v[:,lag,None]
        arc=data['dist'][t,None]-data['dist'][j[:,lag,None]]
        drift=past[:,lag,None]-incumbent
        for axis in (move,drift):
            along=(z-incumbent)*axis.conj()/abs(axis).clip(.15)
            features.extend([along.real,abs(along.imag),abs(axis)])
        features.extend([live[:,lag,None],np.where(live[:,lag,None],arc,0.)])

    def votes(bins):
        for section in bins:
            vote=section[:,1:]
            before=section[:,:1]
            features.extend((vote,before,vote-before))

    hypotheses=np.c_[incumbent,z]
    def proximity(a,b):
        return np.exp(-.5*(abs(a-b)/3.)**2)
    field=(proximity(hypotheses[:,:,None,None],mag[:,None])*w[:,None]).max(3)
    wireless=proximity(hypotheses[:,:,None],rf[:,None])*q[:,None]
    screen=proximity(hypotheses[:,:,None],past[:,None])*live[:,None]
    for source,split in ((field,4),(wireless,7),(screen,7)):
        a,b=source[:,:,1:split],source[:,:,split:]
        votes((source[:,:,0],a.max(2),a.sum(2),b.max(2),b.sum(2),
               (source>.35).sum(2)))
    x=np.round(np.stack(np.broadcast_arrays(*features),axis=-1),5).astype('f4')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite features')
    return z,ok,x


def limit(change,velocity):
    cap=np.where(abs(velocity)<.2,1.,1.5)
    return change*np.minimum(1.,cap/np.maximum(abs(change),1.e-7))
