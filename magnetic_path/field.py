"""Match sections of a surveyed path by distance, never by a query's marker times."""
import numpy as np
from scipy.spatial import cKDTree
from sequence_match.samples import anchors
from . import check

COUNT=4
DEPTHS=(6,12)
NEAR=28
SEP=2.5


def profile(t,v,f,mag,ok):
    """Local distance raster. Restart on a floor change, gap or missing field."""
    n=len(t)
    check(t.shape==v.shape==f.shape==ok.shape==(n,) and mag.shape==(n,3) and
          n>0 and np.isfinite(t).all() and np.all(np.diff(t)>0),'Clock or field')
    good=ok & np.isfinite(mag).all(1) & np.isfinite(f) & np.isfinite(v)
    edge=(good[:-1]&good[1:]&(f[1:]==f[:-1])&(np.abs(np.diff(t)-.5)<=1.e-6)
          &(abs(v[1:])<=2.))
    begin=np.maximum.accumulate(np.where(np.r_[True,~edge],np.arange(n),0))
    move=np.where(np.r_[False,edge],v,0j)
    length=np.cumsum(abs(move))
    track=np.cumsum(move)
    i=np.arange(n)[:,None]
    x=length[:,None]-np.arange(13)
    right=np.maximum(begin[:,None],np.minimum(i,np.searchsorted(length,x,side='left')))
    right[:,0]=np.arange(n)
    left=np.maximum(right-1,begin[:,None])
    left[:,0]=np.arange(n)
    weight=((x-length[left])/np.maximum(1.e-8,length[right]-length[left])).clip(0,1)
    field=np.where(good[:,None],mag,0.)
    values=field[left]+weight[:,:,None]*(field[right]-field[left])
    pos=track[left]+weight*(track[right]-track[left])
    earliest=np.where(weight==1.,right,left)
    valid=(x>=length[begin,None])&good[:,None]&(t[:,None]-t[earliest]<=24.)
    # A stationary period can make the coarse distance interpolation ambiguous.
    depth=np.where(valid[:,12],12,np.where(valid[:,6],6,0))
    return dict(field=values,back=track[:,None]-pos,depth=depth,floor=f)


def routes(w):
    survey=anchors(w)
    z=survey['z']
    reliable=survey['ok']&(survey['error']<=2.)&(survey['floor']==w['f'])&w['valid']
    rows=[]
    for reverse in (False,True):
        a=slice(None,None,-1 if reverse else 1)
        motion=np.r_[0j,np.diff(z[a])]
        r=profile(w['t'][a]*(-1 if reverse else 1),motion,survey['floor'][a],w['mag'][a],reliable[a])
        # Retain the end of each measured moving interval. Keep reverse separately.
        ix=(r['depth']>=6)&(abs(motion)>.05)
        rows.append({k:v[ix] for k,v in r.items()}|dict(z=z[a][ix],error=survey['error'][a][ix],
                    reverse=np.full(ix.sum(),reverse)))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def key(field,back,loc,d):
    # Shortlist by magnetic shape, absolute value, direction and a weak location prior.
    h=d//2
    mag=field[:,[0,h,d]]
    mean=mag.mean(axis=1)
    delta=(mag[:,:2]-mag[:,1:])@np.array([[.8,.0],[.0,.7],[.3,-.3]])
    disp=back[:,d]/d
    return np.column_stack((loc.real/14,loc.imag/14,mean/[12,16,16],
                            (delta/7.).clip(-3,3).reshape(len(loc),4),disp.real*1.6,disp.imag*1.6))


def compare(q,r,ix,idx,dist,loc,d):
    f=q['field'][ix,None,:d+1]
    g=r['field'][idx,:d+1]
    delta=(f-g).clip(-60,60)
    bias=delta.mean(2)
    shape=np.sqrt(np.mean((delta-bias[:,:,None])**2,axis=2))
    grad=abs(np.diff(delta,axis=2)).mean(2)
    active=np.broadcast_to(f.std(2),bias.shape)
    amount=g.std(2)
    xy=abs(q['back'][ix,None,:d+1]-r['back'][idx,:d+1])
    rms=np.sqrt(np.mean(xy**2,axis=2))
    absolute=np.mean(abs(bias),axis=2)
    shift=abs(loc[ix,None]-r['z'][idx])
    cost=(shape.mean(2)/4.+grad.mean(2)/6.+absolute/14.+rms/(1.+.17*d)+
          shift/23.+.14*r['error'][idx]+.09*dist)
    return cost,np.concatenate((abs(bias),shape,grad,active,amount,
          np.stack([rms,xy[:,:,-1],absolute,dist,cost,r['error'][idx],r['reverse'][idx],
                    np.full(cost.shape,d)],axis=-1)),axis=-1)


class Atlas:
    def __init__(self,parts):
        check(len(parts)>0,'Empty survey')
        self.data=r={k:np.concatenate([m[k] for m in parts]) for k in parts[0]}
        self.index={}
        for floor in np.unique(r['floor']):
            for depth in DEPTHS:
                j=np.flatnonzero((r['floor']==floor)&(r['depth']>=depth))
                if len(j):
                    vector=key(r['field'][j],r['back'][j],r['z'][j],depth)
                    self.index[floor,depth]=(j,cKDTree(vector,leafsize=32))

    def search(self,q,loc):
        n=len(loc)
        points=np.full((n,COUNT),np.nan+0j)
        details=np.zeros((n,COUNT,29),dtype=np.float32)
        for (level,d),(ids,tree) in self.index.items():
            use=(q['floor']==level)&np.isfinite(loc)&(q['depth']>=d)
            if d==6 and (level,12) in self.index:
                use&=q['depth']<12
            pos=np.flatnonzero(use)
            for start in range(0,len(pos),512):
                rows=pos[start:start+512]
                x=key(q['field'][rows],q['back'][rows],loc[rows],d)
                ds,match=tree.query(x,k=np.arange(1,1+min(NEAR,len(ids))),eps=.03,workers=1)
                idx=ids[match]
                cost,meta=compare(q,self.data,rows,idx,ds,loc,d)
                z=self.data['z'][idx]
                eligible=abs(z-loc[rows,None])<=48.
                best=np.min(cost,axis=1)
                for j in range(COUNT):
                    valid=eligible.any(1)
                    if not valid.any():
                        break
                    a=np.flatnonzero(valid)
                    b=np.argmin(np.where(eligible,cost,np.inf),axis=1)[a]
                    where=rows[a]
                    centre=z[a,b]
                    points[where,j]=centre
                    nearby=abs(z[a]-centre[:,None])<SEP
                    eligible[a]&=~nearby
                    other=np.min(np.where(~nearby,cost[a],100.),axis=1)
                    details[where,j,:23]=meta[a,b]
                    details[where,j,23:]=np.column_stack([nearby.sum(1),cost[a,b]-best[a],
                        np.minimum(10.,other-cost[a,b]),best[a],np.full(len(a),j),
                        np.sum(nearby&(cost[a]<best[a,None]+.5),axis=1)])
        return points,details
