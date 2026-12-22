"""A rolling 12 s pool. Older seeds cannot see the last four seconds until scoring."""
import numpy as np

K=5
MAG=4
SLOTS=MAG+2
WINDOW=25


def distinct(z,w):
    """At most one vote per neighbourhood from the same magnetic measurement."""
    if z.shape!=w.shape or z.ndim!=2 or not np.isfinite(w).all() or (w<0.).any():
        raise ValueError('Invalid scores')
    if not np.isfinite(z[w>0.]).all():
        raise ValueError('Invalid location')
    z=np.where(w>0.,z,0j)
    row=np.arange(len(z))
    p=np.zeros((len(row),MAG),complex)
    q=np.zeros_like(p.real)
    for k in range(MAG):
        j=w.argmax(1)
        p[:,k]=z[row,j]
        q[:,k]=w[row,j]
        w=np.where(np.round(abs(z-p[:,k,None]),6)<2.5,0.,w)
    return p,q


def inputs(v,f,blocked,raw,old,new):
    """Prepare a single walk. No absolute screen position, ticks of interest or labels."""
    n=len(f)
    if (n==0 or v.shape!=(n,) or raw.shape!=(n,4) or blocked.shape!=(n,)
            or not np.isfinite(v).all() or not np.array_equal(old['level'],new['level'],equal_nan=True)):
        raise ValueError('Invalid inputs')
    ok=np.isfinite(f)&~blocked
    reset=np.r_[True,(f[1:]!=f[:-1])|~ok[1:]|~ok[:-1]]
    start=np.maximum.accumulate(np.where(reset,np.arange(n),0))
    z,w=distinct(np.c_[old['z'],new['z']],np.c_[old['route'],new['route']])
    w*=((old['level']==f)&ok)[:,None]
    heard=ok&(raw[:,0]==f)&np.isfinite(raw).all(1)&(raw[:,3]>0.)
    fix=np.where(heard,raw[:,1]+1j*raw[:,2],0j)
    quality=np.where(heard,np.clip(raw[:,3],0.,1.),0.)
    return dict(start=start,m=z,weight=w,fix=fix,q=quality,ok=ok,move=np.cumsum(v),
                dist=np.cumsum(abs(v)))


def history(data,t,short=False):
    """Each second has four separated magnetic peaks and up to two distinct RF callbacks."""
    if t.ndim!=1 or not len(t) or t.min()<0 or t.max()>=len(data['ok']):
        raise ValueError('Invalid history clock')
    steps=4 if short else 13
    split=2 if short else 4
    lag=2*np.arange(steps)[:,None]+np.r_[np.zeros(MAG+1,int),1]
    j=t[:,None,None]-lag
    use=(j>=data['start'][t,None,None])&(lag<=min(2*steps-1,24))&data['ok'][t,None,None]
    j=j.clip(0)
    move=data['move'][t,None,None]-data['move'][j]
    arc=data['dist'][t,None,None]-data['dist'][j]
    loc=np.concatenate((data['m'][j[:,:,0]],data['fix'][j[:,:,MAG:]]),axis=2)
    w=np.concatenate((data['weight'][j[:,:,0]],data['q'][j[:,:,MAG:]]),axis=2)
    w=np.where(use,w,0.)
    return dict(z=np.where(w>0.,loc+move,0j),w=w,move=np.where(use,move,0j),
                arc=np.where(use,arc,0.),split=split)


def independent(weights):
    """Keep only the strongest matching magnetic peak per second. Keep separate RF ticks."""
    peak=weights[...,:MAG].argmax(-1)
    selected=np.arange(MAG)==peak[...,None]
    weights[...,:MAG]*=selected
    return weights


def early(h):
    """Split off recent observations before generating or fitting the modes."""
    z,w,d=(h[k][:,h['split']:] for k in ('z','w','move'))
    n=len(z)
    points=z.reshape(n,-1)
    weights=w.reshape(n,-1)
    delta=abs(points[:,:,None,None]-z[:,None])
    votes=w[:,None]*np.exp(-.5*(delta/3.)**2)
    votes=independent(votes)
    merit=np.where(weights>0.,votes.sum((2,3))+.5*weights,-1.)
    row=np.arange(n)
    ids=[]
    masks=[]
    for k in range(K):
        i=merit.argmax(1)
        valid=merit[row,i]>0.
        masks.append(valid)
        ids.append(i)
        close=np.round(abs(points-points[row,i,None]),6)<4.
        merit=np.where(valid[:,None]&close,-1.,merit)
    ids=np.stack(ids,1)
    mask=np.stack(masks,1)
    strength=votes[row[:,None],ids]*mask[:,:,None,None]
    relative=z[:,None]-points[row[:,None],ids,None,None]
    total=strength.sum((2,3)).clip(1.e-8)
    def mean(x):
        return (x*strength).sum((2,3))/total
    shift=mean(relative)
    anchor=points[row[:,None],ids]+shift
    travel=mean(d[:,None])
    residual=relative-shift[:,:,None,None]
    dz=d[:,None]-travel[:,:,None,None]
    # Estimate z_j = z_now - (1 + gain) d_j in the older interval alone.
    # Shrink weakly supported angle and stride corrections toward unmodified motion.
    gain=-(strength*dz.conj()*residual).sum((2,3))/((strength*abs(dz)**2).sum((2,3))+16.)
    gain*=np.minimum(1.,.4/abs(gain).clip(.001))
    adjusted=anchor+travel*gain
    ok=mask&(abs(adjusted-anchor)>.25)
    return np.c_[anchor,adjusted],np.c_[0.*gain,gain],np.c_[mask,ok]


def evidence(h,z,gain):
    """Position-independent scores for any hypothesis, including the old screen."""
    if z.ndim!=2 or z.shape!=gain.shape or len(z)!=len(h['w']):
        raise ValueError('Unequal candidate arrays')
    d=h['move'][:,None]
    # Compare each transported hypothesis against the locations observed at that time.
    gap=abs(h['z'][:,None]-z[:,:,None,None]+d*gain[:,:,None,None])
    weight=h['w'][:,None]
    support=weight*np.exp(-.5*(gap/3.)**2)
    cols=[abs(gain),gain.real,abs(gain.imag)]
    blocks=[]
    support_groups=[]
    for part in [slice(h['split'],None),slice(None,h['split'])]:
        span=h['arc'][:,None,part,:]
        groups=[]
        for src in (slice(None,MAG),slice(MAG,None)):
            # At most one vote per time bin and modality, even across two maps.
            a=weight[:,:,part,src].max(3)
            b=support[:,:,part,src].max(3)
            near=np.where(gap[:,:,part,src]<=4.,weight[:,:,part,src],0.).max(3)
            tight=np.where(gap[:,:,part,src]<=2.,weight[:,:,part,src],0.).max(3)
            total=a.sum(2)
            mass=b.sum(2)
            live=near>.04
            total_all=total+np.zeros_like(mass)
            score=mass/total.clip(.01)
            reach=span[:,:,:,src].max(3)
            spread=np.where(live,reach,0.).max(2)-np.where(live,reach,np.inf).min(2)
            cols.extend([total_all,mass,score,b.max(2),tight.sum(2),near.sum(2),
                         live.sum(2),np.maximum(0.,spread),np.maximum(a-b,0.).max(2),
                         b[:,:,:2].sum(2)])
            groups.append((b,live,score))
        peak=np.maximum(groups[0][0],groups[1][0])
        count=(groups[0][1]|groups[1][1]).sum(2)
        both=(groups[0][1]&groups[1][1]).sum(2)
        cols.extend([count,both,peak.sum(2),peak.max(2)])
        support_groups.append(count)
        blocks.append(groups)
    for k in range(2):
        a,b=blocks[0][k][2],blocks[1][k][2]
        cols.extend([b-a,np.minimum(a,b)])
    x=np.round(np.stack(cols,axis=-1),5).astype('f4')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite evidence')
    return x,*support_groups
