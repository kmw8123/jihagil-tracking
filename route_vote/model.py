"""A bounded pool of proposals from two spatial resolutions and 30 s of walking."""
import numpy as np
from motion_bank.model import map_gap,LAG,atlas
from .audit import state,history

TIMES=np.array([0,2,4,6,8,10,12,16,20,24,32,40,48,60])
NAMES=('path','now','second','third','prior','near','broad','fresh','track','backup','marker','joint')
SIZE=1+int(max(TIMES))


def peaks(state0,mark,index,i):
    n=len(i)
    row=np.arange(n)
    base=state0['z'][i]
    level=state0['level'][i]
    loc,w,move,distance,_=history(state0,i,TIMES)
    target,signal,_,_,_=history(mark,i,TIMES)
    dt=TIMES*.5
    scale=3.+.15*distance
    # Start only from hypotheses that actually received weight in this floor segment.
    def valid(a,b):return np.where(b>0,a,base[:,None,None])
    here=valid(loc,w)
    other=valid(target,signal)
    seeds=np.column_stack([base,here[:,:4,:3].reshape(n,-1),
             here[:,4:10:2,:2].reshape(n,-1),here[:,10::2,:1].reshape(n,-1),
             other[:,[0,2,4,7],0]])
    def density(points,weights,x,width=1.):
        u=abs(x[:,:,None,None]-points[:,None])/scale[:,None,:,None]
        return (np.exp(-.5*(u/width)**2)*weights[:,None]).sum(-1)
    a=density(loc,w,seeds)
    b=density(target,signal,seeds)
    prior=.18+.82/(1.+(abs(seeds-base[:,None])/9.)**2)
    long=(a*np.exp(-dt/20.)).sum(-1)
    short=(a*np.exp(-dt/3.)).sum(-1)
    marker=(b*np.exp(-dt/6.)).sum(-1)
    joint=(long+.65*marker)*np.sqrt(prior)
    far=abs(seeds-seeds[row,np.argmax(joint,1),None])>6.
    def center(q,seconds=20.,ref=False):
        pos,mass=(target,signal) if ref else (loc,w)
        x=seeds[row,np.argmax(q,axis=1)]
        dist=abs(x[:,None,None]-pos)/scale[:,:,None]
        wt=mass*np.exp(-dt/seconds)[None,:,None]*np.exp(-.5*dist**2)
        total=wt.sum((1,2))
        mean=(pos*wt).sum((1,2))/np.maximum(1.e-10,total)
        return np.where(total>1.e-6,mean,base)
    recent=center(short,3.)
    near=center(prior*long)
    linked=center(joint,9.)
    # Recompute the old reference with inactive hypotheses excluded from argmax.
    prev=history(state0,i,LAG)
    old,wt,_,walk,_=prev
    old,wt=old[:,:,:3],wt[:,:,:3]
    old=np.where(wt>0,old,base[:,None,None])
    s=np.column_stack([base,old.reshape(n,-1)])
    sigma=3.2+.18*walk
    u=abs(s[:,:,None,None]-old[:,None])/sigma[:,None,:,None]
    bias=.18+.82/(1.+(abs(s-base[:,None])/9.)**2)
    m=(np.exp(-.5*u**2)*wt[:,None]).sum(-1)
    k=np.argmax(bias*(m*np.exp(-LAG/40.)).sum(-1),1)
    scatter=abs(s[row,k,None,None]-old)/sigma[:,:,None]
    weight=wt*np.exp(-LAG/40.)[None,:,None]*np.exp(-.5*scatter**2)
    mean=(old*weight).sum((1,2))/np.maximum(1.e-10,weight.sum((1,2)))
    hits=(wt*np.exp(-.5*(abs(mean[:,None,None]-old)/sigma[:,:,None])**2)).sum(2)>.035
    trust=(hits.sum(1)>=2)&hits[:,:4].any(1)&((abs(mean-base)<=10.)|(hits.sum(1)>=3))
    prev=np.where(trust,mean,base)
    x=np.column_stack([base,here[:,0,:3],prev,near,center(long),recent,linked,
                       center(joint*far,9.),center(marker,6.,True),
                       .5*(linked+center(joint,9.,True))])
    # First moments and likelihoods in heading-compensated coordinates.
    back=x[:,:,None]-move[:,None,:]
    valid_time=i[:,None]-TIMES>=state0['start'][i,None]
    gap=map_gap(index,level[:,None,None],back)
    past=np.maximum(i[:,None]-TIMES,state0['start'][i,None])
    ref=state0['z'][past]
    err=abs(back-ref[:,None,:])
    r=abs(x-base[:,None])
    per=[r,gap[:,:,0],abs(x-near[:,None]),abs(x-recent[:,None]),abs(x-prev[:,None]),
         abs(x-linked[:,None]),abs(x-here[:,0,0,None])]
    context=[np.where(valid_time,distance,0.).max(1),state0['total'][i],state0['gini'][i],mark['total'][i],mark['gini'][i],
         state0['mass'][i,0],state0['mass'][i,1],signal[:,0,0],long.max(1),short.max(1),
         np.minimum(30.,(i-state0['start'][i])*.5)]
    for sec in (4.,15.):
        active=valid_time*np.exp(-dt/sec)
        norm=active.sum(1).clip(1.)[:,None]
        per.extend([(active[:,None]*v).sum(-1)/norm for v in
                    (gap,(gap<=2.),np.minimum(40.,err),1./(1.+(err/5.)**2))])
        context.append((active*abs(move)).sum(1)/norm[:,0])
    for points,weights in ((loc,w),(target,signal)):
        support=density(points,weights,x)
        tight=density(points,weights,x,.55)
        per.extend([support[:,:,0],tight[:,:,0],support.max(-1)])
        for sec in (2.,8.,20.):
            decay=np.exp(-dt/sec)
            evidence=(support*decay).sum(2)
            total=(weights.sum(2)*decay).sum(1).clip(.001)
            per.extend([evidence,evidence/total[:,None],
                 (tight*decay).sum(2),((support>.035)*decay).sum(2)])
    f=np.stack(per,axis=2)
    rows=np.concatenate([np.broadcast_to(np.column_stack(context)[:,None,:],
                         (n,len(NAMES),len(context))),f,
                         f-f[:,4:5],f-f.max(1,keepdims=True)],axis=2)
    return x,rows.astype('f4')


def pool(d,cells,prob,marks,radio,index,idx=None):
    if len(prob)!=len(d['v']) or len(prob)!=len(radio):raise ValueError('Survey clock mismatch')
    a=state(d,cells,prob,6)
    b=state(d,marks,radio,3)
    ids=np.arange(len(prob)) if idx is None else idx
    return tuple(np.concatenate(part) for part in zip(*(peaks(a,b,index,ids[k:k+64])
                    for k in range(0,len(ids),64))))
