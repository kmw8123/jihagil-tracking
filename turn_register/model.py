"""Distance-clock curve registration against training geometry, no local truth on replay."""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from route_transfer.online import cap
from route_evidence.motion import follow
from . import estimate as est,check

LAGS=np.array([2.,4.,6.,9.,12.,16.,20.,25.])
SCALES=np.array([1.,.82,1.20])
MODES=('snap','plain','fixed','shape')


def pieces(z,f):
    # Never turn unobserved inter-floor gaps into walkable horizontal chords.
    cuts=np.r_[0,np.flatnonzero(f[1:]!=f[:-1])+1,len(z)]
    for l,r in zip(cuts[:-1],cuts[1:],strict=True):
        a=z[l:r]
        keep=np.r_[True,abs(np.diff(a))>.05]
        if keep.sum()>=2:
            yield float(f[l]),a[keep]


def vector(z):
    return np.column_stack((z.real,z.imag))


class Map:
    def __init__(self,curves):
        coords=[]
        shapes=[]
        masks=[]
        for z in curves:
            length=np.r_[0.,np.cumsum(abs(np.diff(z)))]
            check((np.diff(length)>0).all(),'Duplicate consecutive point')
            a=np.linspace(0.,length[-1],1+int(np.ceil(length[-1]/.8)))
            point=np.interp(a,length,z)
            past=a[:,None,None]-LAGS*SCALES[:,None]
            coords.append(point)
            shapes.append(point[:,None,None]-np.interp(past,length,z))
            masks.append(past>=-1e-8)
        self.z=np.concatenate(coords)
        self.shapes=np.concatenate(shapes)
        self.mask=np.concatenate(masks)
        self.tree=cKDTree(vector(self.z))


def atlas(rows):
    lines=defaultdict(dict)
    for w in rows:
        for floor,z in pieces(w['z'],w['mark'][:,3]):
            for a in (z,z[::-1]):
                key=tuple(np.round(a,3))
                lines[floor][key]=a
    return {k:Map(list(curves.values())) for k,curves in lines.items()}


def history(v,b,delta):
    # Each slot is the interpolated point exactly L metres back. The
    # right endpoint in an interval never exceeds the current sample.
    start=est.boundaries(b[:,2])
    n=len(b)
    i=np.arange(n)
    first=np.maximum(start,i-72)
    z=b[:,0]+1j*b[:,1]
    u=v.cumsum()
    arc=delta.clip(1e-7).cumsum()
    at=arc[:,None]-LAGS
    ok=(at>=arc[first,None]-1e-10)&np.isfinite(z[:,None])
    j=np.searchsorted(arc,at,side='left').clip(1,n-1)
    j=np.where(ok,j,i[:,None])
    l=np.where(ok,j-1,j)
    ratio=np.where(ok,(at-arc[l])/(arc[j]-arc[l]).clip(1e-10),0.)
    p=z[l]+(z[j]-z[l])*ratio
    step=u[:,None]-(u[l]+(u[j]-u[l])*ratio)
    return ok,np.where(ok,p,0.),np.where(ok,step,0.)


def matching(m,here,dist,ix,hist,gyro,fixed):
    ok,p,v=hist
    curves=m.shapes[ix]
    mask=m.mask[ix]&ok[:,None,None,:]
    variance=(.9+.135*LAGS)**2
    w=mask/variance
    n=mask.sum(-1)
    # Regress the map displacement on the measured displacement, with
    # heading regularization. A common rotation preserves the actual turn.
    cross=(curves*v[:,None,None,:].conj()*w).sum(-1)
    cross+=(10. if gyro else 4.)
    yaw=1. if fixed else cross/np.maximum(1e-8,abs(cross))
    shape=v[:,None,None,:] if fixed else v[:,None,None,:]*yaw[:,:,:,None]
    err=abs(shape-curves)**2
    path=abs((m.z[ix][:,:,None,None]-curves)-p[:,None,None,:])
    fit=(np.minimum(err*w,9.)*mask).sum(-1)
    old=(np.minimum((path/4.8)**2,6.)*mask).sum(-1)
    quality=fit/n.clip(1)
    cost=.45*fit+.16*old+.9*(ok.sum(-1)[:,None,None]-n)
    if not fixed:
        cost+=(3. if gyro else 1.25)*(1.-yaw.real)
    cost+=.5*((SCALES-1.)/.20)**2+.5*(dist[:,:,None]/3.65)**2
    cost=np.where((n>=3)&(dist[:,:,None]<=15.),cost,1e5)
    # Pick the best scale per directed sample, de-emphasizing duplicate branches.
    j=cost.argmin(2)
    row=np.arange(len(ix))
    a=row[:,None]
    col=np.arange(ix.shape[1])[None,:]
    cost=cost[a,col,j]
    loss=quality[a,col,j]
    pts=m.z[ix]
    best=cost.argmin(1)
    mode=pts[row,best]
    gap=cost-cost[row,best,None]
    radius=abs(pts-mode[:,None])
    competing=np.where(radius>4.5,gap,1e5).min(1)
    weights=np.exp(-gap)*(radius<=3.)
    center=(pts*weights).sum(1)/weights.sum(1)
    support=.4+.6*np.minimum(1.,competing/2.)
    reliability=np.exp(-.28*loss[row,best])*support
    use=(cost[row,best]<13.)&(loss[row,best]<3.5)
    diff=center-here
    return np.where(use,.90*reliability*diff*np.minimum(1.,7./abs(diff).clip(.01)),0j)


def offsets(b,v,gyro,beta,maps):
    f=b[:,2]
    z=b[:,0]+1j*b[:,1]
    out={k:np.zeros(len(v),complex) for k in MODES}
    hist=history(v,b,est.clock(v,f,gyro,beta))
    raw=history(v,b,abs(v))
    for level,m in maps.items():
        valid=(f==level)&np.isfinite(z)&(hist[0].sum(1)>=3)
        rows=np.flatnonzero(valid)
        for begin in range(0,len(rows),80):
            i=rows[begin:begin+80]
            dist,ix=m.tree.query(vector(z[i]),k=min(96,len(m.z)))
            snap=m.z[ix[:,0]]-z[i]
            out['snap'][i]=np.where(dist[:,0]<=7.,snap,0j)
            for mode in MODES[1:]:
                query=tuple(q[i] for q in (raw if mode=='plain' else hist))
                out[mode][i]=matching(m,z[i],dist,ix,query,gyro,mode=='fixed')
    return out


def replay(obs,beta,maps):
    check(set(obs)=={'base','v','gyro'},'Unexpected observation')
    b=obs['base']
    v=obs['v']
    check(len(v)>=2 and b.shape==(len(v),3) and np.isfinite(v).all() and
          np.all(np.isfinite(b).any(1)==np.isfinite(b).all(1)),'Partial display or bad motion')
    out={}
    for k,shift in offsets(b,v,obs['gyro'],beta,maps).items():
        target=b.copy()
        target[:,0]+=shift.real
        target[:,1]+=shift.imag
        out[k]=follow(b,target,'heading')
    return out
