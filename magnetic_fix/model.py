"""Learn absolute reliability of transported magnetic locations without a display prior."""
import numpy as np
from route_transfer.online import cap
from . import check

LAGS=(0,1,2,3,4,5,6,7,8,9,10,12,14,16,19,22,25,28)
ORIGIN=(0,3,7,12,19)
WIDTH=10+5*10+5


def clock(w):
    t,v,f,z,q=(w[k] for k in ('t','v','floor','z','q'))
    n=len(v)
    check(n and t.shape==v.shape==f.shape==(n,) and z.shape==q.shape==((n+1)//2,8)
          and np.isfinite(t).all() and np.isfinite(v).all() and np.isfinite(z).all()
          and np.all((q>=0)&(q<=1)) and np.all(np.diff(t)>0),'Corrupt magnetic stream')
    ok=np.isfinite(f)
    fresh=np.r_[True,~(ok[1:]&ok[:-1]&(f[1:]==f[:-1])&(abs(np.diff(t)-.5)<1.e-6))]
    return np.maximum.accumulate(np.where(fresh,np.arange(n),0))


def candidates(w,target):
    # Last whole-second grid, then 3, 7, 12 and 19 seconds back. Transport with raw v.
    floor=w['floor']
    start=clock(w)
    check(target.ndim==1 and np.all((target>=0)&(target<len(start))),'Bad query time')
    k=target//2
    pos=np.cumsum(w['v'])
    dist=np.cumsum(abs(w['v']))
    t=k*2
    j=k[:,None]-np.array(LAGS)
    valid=(2*j>=start[t,None])&np.isfinite(floor[t,None])&(t[:,None]>=start[target,None])
    j=j.clip(0)
    q=w['q'][j]*valid[:,:,None]
    cell=w['z'][j]+(pos[target,None]-pos[j*2])[:,:,None]
    # Keep the full recent grid and the two best cells at each older snapshot.
    src=np.r_[np.zeros(8,int),np.repeat([LAGS.index(n) for n in ORIGIN[1:]],2)]
    pick=np.column_stack([np.tile(np.arange(8),(len(k),1))]+[
        np.argsort(-q[:,a,:],axis=1,kind='stable')[:,:2] for a in src[8::2]])
    row=np.arange(len(k))[:,None]
    a=q[row,src,pick]
    x=cell[row,src,pick]
    i,col=np.nonzero(a>0.)
    if not len(i):
        return np.empty((0,WIDTH),'f4'),i,np.empty(0,complex)
    origin=x[i,col]
    ref=src[col]
    lag=np.array(LAGS)[ref]
    elapsed=dist[target[i]]-dist[2*j[i,ref]]
    direct=abs(pos[target[i]]-pos[2*j[i,ref]])
    # Maximum one vote per measured second even when the grid is dense.
    delta=cell[i]-origin[:,None,None]
    gap=abs(delta)
    rating=q[i]
    consistency=rating/(1.+(gap/3.)**2)
    top=consistency.argmax(2)
    one=np.arange(len(i))[:,None],np.arange(len(LAGS)),top
    peak=consistency[one]
    quality=rating[one]
    separation=gap[one]
    local=(separation<=4.)&(quality>0.)
    competitor=np.where(gap>7.,rating,0.).max(2)
    momentum=np.maximum(0.,1.-(separation/5.)**2)*quality**2
    wt=momentum*(.94**np.array(LAGS))
    denom=wt.sum(1).clip(.00001)
    offset=(delta[one]*wt).sum(1)/denom
    proposal=origin+offset
    spread=np.sqrt((abs(delta[one]-offset[:,None])**2*wt).sum(1)/denom)
    feat=[a[i,col],lag,elapsed,direct,elapsed-direct,abs(offset),spread,denom,
          np.minimum(60,target[i]-start[target[i]]),abs(w['v'][target[i]])]
    for lo,hi in ((0,1),(1,4),(4,8),(8,13),(13,len(LAGS))):
        s=slice(lo,hi)
        b=peak[:,s]
        r=competitor[:,s]
        ok=local[:,s]
        vote=momentum[:,s]
        center=(delta[one][:,s]*vote).sum(1)/vote.sum(1).clip(.00001)
        feat.extend([valid[i,s].sum(1),b.max(1),b.mean(1),ok.sum(1),(b>=.55).sum(1),
                     r.max(1),r.mean(1),(b>r).sum(1),quality[:,s].mean(1),
                     abs(center-offset)])
    for n in (2,6,12,24,48):
        old=np.maximum(start[target[i]],target[i]-n)
        feat.append(dist[target[i]]-dist[old]-abs(pos[target[i]]-pos[old]))
    features=np.round(np.column_stack(feat),5).astype('f4')
    check(features.shape==(len(i),WIDTH) and np.isfinite(features).all() and
          np.isfinite(proposal).all(),'Bad features')
    return features,i,proposal


def select(prob,row,z,n):
    check(prob.shape==row.shape==z.shape and np.isfinite(prob).all() and
          np.all((prob>=0)&(prob<=1)) and np.isfinite(z).all(),'Bad output')
    best=np.full(n,-1.)
    np.maximum.at(best,row,prob)
    # Ties prefer the first (most recent) hypothesis.
    use=prob==best[row]
    idx=np.full(n,len(z))
    np.minimum.at(idx,row[use],np.flatnonzero(use))
    return np.r_[z,0j][idx],best


def project(w,predict):
    t=w['t']
    j=np.arange(0,len(t),2)
    x,row,z=candidates(w,j)
    p,q=select(predict(x) if len(x) else np.empty(0),row,z,len(j))
    u=np.cumsum(w['v'])
    i=np.arange(len(t))//2
    point=p[i]+u-u[2*i]
    return point,np.where(clock(w)<=2*i,q[i],-1.)


def follow(w,base,point,confidence,cut,carry=True):
    n=len(base)
    check(base.shape==(n,3) and np.isfinite(base).all() and point.shape==confidence.shape==(n,)
          and np.isfinite(point).all() and np.isfinite(confidence).all(),'Bad display stream')
    start=clock(w)
    out=base.copy()
    moved=np.zeros(n,bool)
    prev=None
    fix=None
    shift=0j
    history=[]
    for i,(x,y,f) in enumerate(base):
        b=complex(x,y)
        if i==start[i] or (i and base[i-1,2]!=f) or w['floor'][i]!=f:
            fix=None
            history.clear()
            shift=0j
        else:
            step=w['v'][i]
            history=[(j,z+step) for j,z in history if i-j<=6]
            if fix is not None:
                at,z=fix
                fix=(at,z+step) if carry and i-at<=12 else None
            if i%2==0 and confidence[i]>=cut:
                # Two distinct whole seconds must agree before moving the screen.
                if any(abs(z-point[i])<=4. for _,z in history):
                    fix=i,point[i]
                history.append((i,point[i]))
        desired=0j
        if fix is not None:
            at,z=fix
            # Suppress very small perturbations, bound the correction and fade after 3 s.
            if abs(z-b)>2.:
                desired=cap(z-b,36.)*.9*min(1.,(13.-(i-at))/7.)
                moved[i]=True
        shift+=cap(.4*(desired-shift),1.3)
        here=b+shift
        prev=here if prev is None or abs(here-prev)<=1.5 else prev+cap(here-prev,1.5)
        out[i,:2]=(prev.real,prev.imag)
    return out,moved
