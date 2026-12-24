"""Map each distinct, uninterrupted survey arc to directed samples at 0.65 m."""
import numpy as np
from scipy.spatial import cKDTree
from sequence_match.samples import anchors
from . import check

SPACING=.65
NEIGHBORS=18
BEAM=24
FIELDS=('z','floor','mag','tangent','error','remaining','backward')
SLOTS=('fresh','track','consensus')
INFO=15


def routes(w):
    a=anchors(w)
    z=a['z']
    good=a['ok']&(a['floor']==w['f'])&(a['error']<=2.)&w['valid']&np.isfinite(w['mag']).all(1)
    link=(good[1:]&good[:-1]&(a['floor'][1:]==a['floor'][:-1])
          &(abs(np.diff(w['t'])-.5)<1.e-6)&(abs(np.diff(z))<=2.))
    intervals=np.flatnonzero(np.diff(np.r_[False,link,False].astype(int))).reshape(-1,2)
    rows=[]
    for start,last in intervals:
        loc=z[start:last+1]
        length=np.r_[0.,np.cumsum(abs(np.diff(loc)))]
        if length[-1]<4.:
            continue
        x=np.arange(0.,length[-1],SPACING)
        def at(value):
            return np.interp(x,length,value[start:last+1])
        path=at(z)
        mag=np.column_stack([at(channel) for channel in w['mag'].T])
        err=at(a['error'])
        n=len(x)
        j=np.arange(n)
        direction=path[np.minimum(n-1,j+2)]-path[np.maximum(0,j-2)]
        unit=direction/np.maximum(abs(direction),.25)
        for sign in (1,-1):
            rows.append(dict(z=path[::sign],mag=mag[::sign],tangent=sign*unit[::sign],
                        floor=np.full(n,a['floor'][start]),error=err[::sign],remaining=n-1-j,
                        backward=np.full(n,sign<0)))
    return rows


def descriptor(z,mag,h):
    return np.column_stack((z.real/9.,z.imag/9.,mag/[9.,10.,10.],h.real,h.imag))


class Atlas:
    def __init__(self,rows):
        self.tree={}
        check(rows,'No directed survey')
        for key in FIELDS:
            setattr(self,key,np.concatenate([r[key] for r in rows]))
        for floor in np.unique(self.floor):
            ix=np.flatnonzero(self.floor==floor)
            self.tree[floor]=ix,cKDTree(descriptor(self.z[ix],self.mag[ix],self.tangent[ix]))

    def seeds(self,z,mag,h,floor,ok):
        ids=np.full((len(z),NEIGHBORS),-1,int)
        for f,(ix,tree) in self.tree.items():
            i=np.flatnonzero(ok&(floor==f))
            if not len(i):
                continue
            k=min(NEIGHBORS,len(ix))
            _,row=tree.query(descriptor(z[i],mag[i],h[i]),k=k,workers=1)
            ids[i,:k]=ix[row.reshape(len(i),k)]
        return ids


def inputs(t,v,base,mag,valid):
    n=len(t)
    check(n and t.shape==v.shape==valid.shape==(n,) and base.shape==mag.shape==(n,3)
          and valid.dtype==bool and np.isfinite(t).all() and (np.diff(t)>0).all()
          and np.isfinite(v).all(),'Input dimensions or timing')
    ok=valid&np.isfinite(mag).all(1)&np.isfinite(base).all(1)
    linked=(ok[1:]&ok[:-1]&(abs(np.diff(t)-.5)<1.e-6)&(base[1:,2]==base[:-1,2])&(abs(v[1:])<=2.))
    i=np.arange(n)
    start=np.maximum.accumulate(np.where(np.r_[True,~linked],i,0))
    u=np.cumsum(v)
    delta=u-u[np.maximum(start,i-5)]
    h=delta/np.maximum(abs(delta),.8)
    z=base[:,0]+1j*base[:,1]
    return ok,start,z,h


def replay(a,t,v,base,mag,valid):
    ok,start,z,h=inputs(t,v,base,mag,valid)
    seeds=a.seeds(z,mag,h,base[:,2],ok)
    n=len(z)
    p=np.full((n,3),np.nan+0j)
    meta=np.zeros((n,3,INFO),np.float32)
    keep=None
    branches=np.array([-1,0,1])
    for i in range(n):
        if i==start[i]:
            keep=None
        new=seeds[i]
        new=new[new>=0]
        if not len(new):
            keep=None
            continue
        m=len(new)
        d=abs(v[i])
        if keep is not None:
            j,old,length,residual=keep
            want=residual+d
            advance=np.rint(want/SPACING).astype(int)[:,None]+branches
            left=want[:,None]-advance*SPACING
            source,side=np.nonzero((advance>=0)&(advance<=a.remaining[j,None])&(abs(left)<.85))
            prev=j[source]
            next_id=prev+advance[source,side]
            ids=np.concatenate((new,next_id))
            step_error=abs(a.z[next_id]-a.z[prev]-v[i])
            slip=left[source,side]
        else:
            ids=new
        loc=a.z[ids]
        diffs=abs(a.mag[ids]-mag[i])
        magnetic=(np.minimum(diffs,35.)/[7.,8.,8.]).mean(1)
        turn=abs(h[i]-a.tangent[ids])
        distance=abs(loc-z[i])
        # Weights depend on traveled distance so repeated still frames do not
        # create an ever stronger match.
        instant=magnetic+.38*turn+.035*distance+.08*a.error[ids]
        cost=instant.copy()
        span=np.zeros(len(ids))
        skew=np.zeros(len(ids))
        if keep is not None:
            alpha=min(.45,.045+.12*d)
            span[m:]=np.minimum(length[source]+d,50.)
            skew[m:]=slip
            regular=.38*step_error+.24*abs(slip)
            cost[m:]=(1.-alpha)*old[source]+alpha*(instant[m:]+regular)
        rank=cost+.62*np.exp(-span/4.)+.012*distance
        rank[distance>26.]=np.inf
        order=np.argsort(rank,kind='stable')
        order=order[np.isfinite(rank[order])]
        if not len(order):
            keep=None
            continue
        # Keep the best arrival at a given directed sample. Distinct traces
        # sharing one physical location are still separate hypotheses.
        first=np.unique(ids[order],return_index=True)[1]
        pick=order[np.sort(first)[:BEAM]]
        keep=ids[pick],cost[pick],span[pick],skew[pick]
        top=pick[0]
        same=abs(loc[pick]-loc[top])<3.
        other=np.flatnonzero(~same)
        margin=rank[pick[other[0]]]-rank[top] if len(other) else 3.
        weights=np.exp(-3.*(rank[pick]-rank[top]))
        center=(loc[pick][same]*weights[same]).sum()/weights[same].sum()
        fresh=np.argmin(rank[:m])
        for col,k in enumerate((fresh,top,top)):
            if not np.isfinite(rank[k]):
                continue
            point=loc[k] if col!=2 else center
            p[i,col]=point
            if col==0:
                # Instantaneous control never sees retained paths, including
                # through runner-up distance or other confidence descriptors.
                members=np.flatnonzero(np.isfinite(rank[:m]))
                near=abs(loc[members]-point)<3.
                wt=np.exp(-3.*(rank[members]-rank[k]))
                local_margin=(rank[members[~near]].min()-rank[k] if (~near).any() else 3.)
                support=(near.sum(),wt[near].sum()/wt.sum(),local_margin,0.,0.,0.)
            else:
                near=abs(loc[pick]-point)<3.
                support=(near.sum(),weights[near].sum()/weights.sum(),margin,
                         rank[k]-rank[top],abs(point-loc[top]),abs(point-center))
            meta[i,col]=(cost[k],instant[k],span[k],abs(skew[k]),magnetic[k],turn[k],a.error[ids[k]],
                         a.backward[ids[k]],*support,abs(point-z[i]))
    return p,meta
