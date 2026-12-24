"""Build candidate evidence in the query's local inertial frame, using a causal history."""
import numpy as np
from . import check

WINDOW=20
WIDTH=54
NUM=10
COLS=('v','base','reference','z','score')


def coords(matrix):
    return matrix[:,0]+1j*matrix[:,1]


def stream(d,n):
    return {k:d[k][:(n+1)//2 if k in ('z','score') else n] for k in COLS}


def parts(d):
    check(set(d)==set(COLS),'Unexpected query field')
    v=d['v']
    b=d['base']
    n=len(v)
    check(n>0 and b.shape==(n,3) and d['reference'].shape==(n,)
          and d['z'].shape==d['score'].shape==((n+1)//2,8),'Candidate dimensions')
    valid=np.isfinite(v)&np.isfinite(b).all(1)&(b[:,2]==d['reference'])
    reset=np.r_[True,(b[1:,2]!=b[:-1,2])|~valid[1:]|~valid[:-1]]
    begin=np.maximum.accumulate(np.where(reset,np.arange(n),0))
    steps=np.where(valid,v,0j)
    return valid,begin,np.cumsum(steps),np.cumsum(abs(steps))


def cloud(d,t,flags):
    good,begin,u,length=flags
    j=t[:,None]//2-np.arange(WINDOW)
    k=np.maximum(0,j)
    q=d['score'][k].astype(float)
    z=d['z'][k]
    ok=(2*j>=begin[t,None])&good[t,None]
    q=np.where(ok[...,None]&np.isfinite(z)&np.isfinite(q),np.clip(q,0.,1.),0.)
    move=u[t,None]-u[2*k]
    qidx=np.argsort(-q,axis=-1,kind='stable')
    q=np.take_along_axis(q,qidx,axis=-1)
    center=np.nan_to_num(coords(d['base'][t]))
    p=np.where(q>0.,np.take_along_axis(z,qidx,axis=-1)+move[...,None],center[:,None,None])
    dist=np.where(ok,length[t,None]-length[2*k],0.)
    return center,p,q,np.where(ok,move,0j),dist


def options(base,p,q):
    # Latest peaks, strongest historical peaks and the centers of two time scales.
    ii=np.arange(len(p))
    peak=q[:,:,0]
    z=p[:,:,0]
    def winner(start,stop):
        strength=peak[:,start:stop]*.96**np.arange(stop-start)
        index=start+strength.argmax(1)
        return z[ii,index],peak[ii,index]>0
    z1,b1=winner(1,5)
    z2,b2=winner(5,11)
    z3,b3=winner(11,20)
    diff=abs(z[:,:,None]-z[:,None,:])
    votes=(peak[:,None,:]**2)/(1.+(diff/3.)**2)
    def centroid(span):
        weight=votes[:,:span,:span]*(.93**np.arange(span))
        score=weight.sum(-1)*(peak[:,:span]>0)
        a=weight[ii,score.argmax(1)]
        count=a.sum(1)
        best=(a*z[:,:span]).sum(1)/np.maximum(1.e-12,count)
        return np.where(count>0,best,base),count>0
    c1,v1=centroid(5)
    c2,v2=centroid(20)
    proposals=np.column_stack((base,p[:,0,:4],z1,z2,z3,c1,c2))
    ok=np.column_stack((np.ones(len(p),bool),q[:,0,:4]>0,b1,b2,b3,v1,v2))
    return proposals,ok


def block(d,ix,flags):
    center,p,q,move,length=cloud(d,ix,flags)
    z,valid=options(center,p,q)
    row=np.arange(len(z))[:,None,None]
    frame=np.arange(WINDOW)[None,None,:]
    delta=p[:,None]-z[:,:,None,None]
    # Broaden the support radius when the displacement is long.
    denom=2.7+.145*length[:,None,:,None]
    affinity=q[:,None]/(1.+(abs(delta)/denom)**2)
    pick=affinity.argmax(3)
    loc=p[row,frame,pick]
    err=loc-z[:,:,None]
    power=q[row,frame,pick]
    votes=np.take_along_axis(affinity,pick[:,:,:,None],axis=3)[:,:,:,0]
    mag=abs(err)
    near=(mag<=3.)&(power>0)
    broad=(mag<=5.)&(power>0)
    peak=q[:,None,:,0]
    cols=[]
    def add(*args):
        cols.extend(np.broadcast_to(a,z.shape) for a in args)
    add(votes[:,:,0],votes[:,:,1],np.where(power[:,:,0]>0,np.minimum(mag[:,:,0],30.),30.),power[:,:,0],
        peak[:,:,0],peak[:,:,0]-q[:,None,0,1],pick[:,:,0])
    for a,b in ((0,3),(3,8),(8,20)):
        s=slice(a,b)
        support=votes[:,:,s]
        weight=support**1.5
        scale=weight.sum(2)+1.e-9
        mean=(err[:,:,s]*weight).sum(2)/scale
        gauss=(weight*abs(err[:,:,s]-mean[...,None])).sum(2)/scale
        length0=length[:,None,b-1]
        chord=move[:,None,b-1]
        signed=mean*chord.conj()/np.maximum(.75,abs(chord))
        top=peak[:,:,s]
        add(support.max(2),support.mean(2),near[:,:,s].sum(2),broad[:,:,s].sum(2),
            (near[:,:,s]&(pick[:,:,s]==0)).sum(2),np.where(broad[:,:,s],power[:,:,s],0.).max(2),
            top.max(2),top.mean(2),abs(mean),gauss,signed.real,abs(signed.imag),length0,
            np.minimum(1.,abs(chord)/np.maximum(.75,length0)))
    # Relative support across time, without a candidate ID or a distance to the display.
    a=votes[:,:,:5].mean(2)
    b=votes[:,:,5:].mean(2)
    add(a-b,a*b,(broad[:,:,:-1]&broad[:,:,1:]).sum(2),
        (votes>.4).sum(2),ix[:,None]%2)
    x=np.stack(cols,axis=2).astype('f4')
    check(x.shape==(len(ix),NUM,WIDTH) and np.isfinite(x).all(),'Non-finite descriptor')
    valid&=flags[0][ix,None]
    return x,z,valid


def features(d,ticks):
    ix=np.asarray(ticks,dtype=int)
    flags=parts(d)
    check(ix.ndim==1 and len(ix)>0 and ix.min()>=0 and ix.max()<len(d['v']),'Tick range')
    batches=[block(d,ix[i:i+96],flags) for i in range(0,len(ix),96)]
    return tuple(np.concatenate(a) for a in zip(*batches,strict=True))
