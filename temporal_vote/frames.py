"""Relative evidence for each alternative vs. the incumbent, ordered newest first."""
import numpy as np
from corridor_posterior import field
from . import check

SPAN=16
CHANNELS=28
COUNT=13
# Meter-scale comparisons must agree after coordinate rotation or translation.
EPS=1.e-8


def choices(center,p,q):
    rows=np.arange(len(center))
    z=p[:,:,0]
    strength=q[:,:,0]
    options=[p[:,0]]
    masks=[q[:,0]>0]
    for a,b in ((1,5),(5,10),(10,16)):
        peak=strength[:,a:b]*.95**np.arange(b-a)
        j=a+peak.argmax(1)
        options.append(z[rows,j,None])
        masks.append(strength[rows,j,None]>0)
    for n in (4,16):
        pos=z[:,:n]
        mass=strength[:,:n]**2*.93**np.arange(n)
        kernel=mass[:,None,:]/(1.+(abs(pos[:,:,None]-pos[:,None,:])/3.)**2)
        i=np.argmax(kernel.sum(2)*(mass>0.),axis=1)
        w=kernel[rows,i,:]
        s=w.sum(1)
        options.append(((pos*w).sum(1)/np.maximum(1.e-9,s))[:,None])
        masks.append(s[:,None]>0)
    loc=np.column_stack(options)
    dist=abs(loc-center[:,None])
    ok=np.column_stack(masks)&(dist>.35+EPS)&(dist<65.-EPS)
    return loc,ok


def block(d,ix,flags):
    valid,start,u,_=flags
    center,p,q,move,length=field.cloud(d,ix,flags)
    p,q,move,length=(a[:,:SPAN] for a in (p,q,move,length))
    loc,ok=choices(center,p,q)
    ok&=valid[ix,None]
    # Match the strongest local observation around each hypothesis. The
    # baseline always participates, even if the lattice does not support it.
    cand=np.column_stack((center,loc))
    delta=p[:,None]-cand[:,:,None,None]
    dist=abs(delta)
    strength=q[:,None]
    near=strength/(1.+(dist/2.5)**2)
    wide=strength/(1.+(dist/5.)**2)
    broad=wide.max(-1)
    gap=np.where(strength>0.,dist,65.).min(-1)
    rival=np.where(dist>5.+EPS,strength,0.).max(-1)
    match=near.max(-1)
    top=q[:,:,0]
    peak=np.where(top[:,None]>0.,dist[:,:,:,0],65.)
    j=ix[:,None]//2-np.arange(SPAN)
    supported=(2*j>=start[ix,None])&valid[ix,None]
    k=np.where(supported,2*j,ix[:,None])
    projected=field.coords(d['base'])[k]+move
    projected=np.where(supported,projected,center[:,None])
    past=abs(cand[:,:,None]-projected[:,None])
    offset=loc-center[:,None]
    axis=offset/np.maximum(.10,abs(offset))
    shift=(projected-center[:,None])[:,None,:]*axis[:,:,None].conj()
    along=move[:,None]*axis[:,:,None].conj()
    sep=abs(offset)[:,:,None]
    clip=lambda a: np.minimum(a,12.)/6.
    signed=lambda a: np.clip(a,-10.,10.)/5.
    cols=[]
    for a in (match,broad,rival,clip(peak),clip(gap),clip(past)):
        cols.extend([a[:,:1],a[:,1:]])
    cols.extend([match[:,1:]-match[:,:1],broad[:,1:]-broad[:,:1],
                 top[:,None],(top-q[:,:,1])[:,None],clip(sep),np.minimum(1.,sep/30.),
                 signed(shift.real),clip(abs(shift.imag)),signed(along.real),clip(abs(along.imag)),
                 clip(length[:,None]),clip(abs(move[:,None])),(top>0.)[:,None],
                 (gap[:,1:]<=3.+EPS),(gap[:,:1]<=3.+EPS),supported[:,None]])
    x=np.stack(np.broadcast_arrays(*cols),axis=-1).astype('f4')
    x=np.where(supported[:,None,:,None],x,0.)
    check(x.shape==(len(ix),COUNT,SPAN,CHANNELS) and np.isfinite(x).all(),'Features')
    return x,loc,ok


def batches(d,ix):
    flags=field.parts(d)
    check(len(ix)>0 and ix.ndim==1 and ix.min()>=0 and ix.max()<len(d['v']),'Query ticks')
    for j in range(0,len(ix),64):
        yield block(d,ix[j:j+64],flags)
