"""Score every transported signal hypothesis using only relative causal evidence."""
import numpy as np
from route_vote.audit import state,history

TIMES=np.array([0,2,4,6,8,12,16,20,24,32,40,48,60])
TOP=4
SLOTS=len(TIMES)*TOP


def block(s,i):
    if not len(i):raise ValueError('Empty observation batch')
    n=len(i)
    loc,w,move,length,active=history(s,i,TIMES)
    u=w.reshape(n,-1)
    z=loc.reshape(n,-1)
    mask=u>1.e-8
    # Each row describes a point implied by a real earlier signal and the intervening motion.
    # No feature includes a location coordinate, even when the survey is registered.
    j=(i[:,None]-TIMES).clip(0)
    j0=np.maximum(j,s['start'][i,None])
    age=np.broadcast_to(TIMES*.5,j.shape)
    m=abs(move)
    def extend(x):return np.repeat(x,TOP,axis=1)
    per=[np.log(.001+u),u,extend(age),extend(length),extend(m),extend(m/(1.+length)),
        extend(length-m),extend(s['total'][j0]),extend(s['gini'][j0]),
        extend(w[:,:,0]),u/np.maximum(.001,extend(w[:,:,0])),
        extend(w.sum(2)),np.broadcast_to(np.arange(SLOTS)%TOP,u.shape)]
    # Estimate how well a translated observation agrees with other time steps. A zero
    # mass cell does not contribute to any support statistic, including repeated scans.
    sigma=2.8+.13*length
    dist=abs(z[:,:,None,None]-loc[:,None])
    hit=(np.exp(-.5*(dist/sigma[:,None,:,None])**2)*w[:,None]).sum(3)
    narrow=(np.exp(-.5*(dist/2.2)**2)*w[:,None]).sum(3)
    close=(dist<=5.)*w[:,None]
    total=w.sum(2)
    per.extend([hit[:,:,0],narrow[:,:,0],hit.max(2),narrow.max(2)])
    for horizon in (2.,8.,25.):
        decay=np.exp(-age/horizon)
        denom=(decay*total).sum(1).clip(.005)
        evidence=(hit*decay[:,None]).sum(2)
        tight=(narrow*decay[:,None]).sum(2)
        count=((hit>.035)*decay[:,None]).sum(2)
        per.extend([evidence,tight,count,evidence/denom[:,None],tight/denom[:,None],
                    (close.sum(3)*decay[:,None]).sum(2)/denom[:,None],
                    evidence/evidence.max(1,keepdims=True,where=mask,initial=.001),
                    count/count.max(1,keepdims=True,where=mask,initial=.001)])
    # Similarity of each displacement to local motion, independent of global bearing.
    direction=move/(m+.1)
    now=direction[:,1:2]
    per.extend([extend((np.conj(direction)*now).real),extend(abs((np.conj(direction)*now).imag))])
    # Only comparisons with times at or after the last floor reset.
    per[-2]=np.where((i[:,None]-TIMES[1])>=s['start'][i,None],per[-2],0.)
    per[-1]=np.where((i[:,None]-TIMES[1])>=s['start'][i,None],per[-1],0.)
    feat=np.stack(per,axis=2)
    feat=np.where(mask[:,:,None],feat,0.)
    return z,mask,feat.astype('f4')


def collect(d,pts,p,i):
    if len(pts)<TOP or p.shape!=(len(d['v']),len(pts)) or not np.isfinite(p).all() or np.any(p<0.):
        raise ValueError('Bad signal likelihood')
    s=state(d,pts,p,TOP)
    for k in range(0,len(i),128):
        idx=i[k:k+128]
        yield idx,block(s,idx)


def output(z,w,base):
    """Choose a tight mode and interpolate within the winning group."""
    dist=abs(z[:,:,None]-z[:,None,:])
    votes=(np.exp(-.5*(dist/4.)**2)*w[:,None]).sum(2)
    proximity=abs(z-base[:,None])
    prior=.25+.75/(1.+(proximity/8.)**2)
    def peak(a):
        k=np.where(w>0,a,-1.).argmax(1)
        ix=np.arange(len(w))
        ref=dist[ix,k]
        local=w*np.exp(-.5*(ref/4.2)**2)
        mass=local.sum(1)
        mean=(z*local).sum(1)/mass.clip(1.e-10)
        return np.where(mass>1.e-8,mean,base),mass
    pure,support=peak(votes)
    guided,_=peak(votes*prior)
    return pure,guided,support
