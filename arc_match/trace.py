"""Search observed same-level traces by metric arc length. Never mirror or join walks."""
import numpy as np
from scipy.spatial import cKDTree
from sequence_match.samples import anchors
from . import check

BACK=np.array([2.,4.,7.,11.,16.])
DEPTH=(2,4,5)
COUNT=4


def behind(z,arc,start,ticks):
    """Walk back a fixed distance; earlier end of a pause is safe, later isn't."""
    x=arc[ticks,None]-BACK
    good=x>=arc[start[ticks,None]]
    right=np.searchsorted(arc,x,side='left')
    right=np.maximum(start[ticks,None],np.minimum(right,ticks[:,None]))
    left=np.maximum(right-1,start[ticks,None])
    w=np.clip((x-arc[left])/np.maximum(1.e-9,arc[right]-arc[left]),0.,1.)
    origin=z[left]+(z[right]-z[left])*w
    return z[ticks,None]-origin,good,left,right,w


def encode(w):
    a=anchors(w)
    z,f=a['z'],a['floor']
    n=len(z)
    check(np.allclose(np.diff(w['t']),.5,rtol=0.,atol=1.e-6),'Timing gap in training')
    ok=a['ok']&(a['error']<=2.)&np.isfinite(w['f'])&(f==w['f'])
    d=abs(np.diff(z))
    edge=ok[1:]&ok[:-1]&(f[1:]==f[:-1])&(d<=2.)
    start=np.maximum.accumulate(np.where(np.r_[True,~edge],np.arange(n),0))
    arc=np.cumsum(np.r_[0.,np.where(edge,d,0.)])
    ix=np.flatnonzero(ok & (arc-arc[start]>=4.) & np.r_[False,d>.05])
    delta,valid,*_=behind(z,arc,start,ix)
    return dict(z=z[ix],floor=f[ix],delta=delta,depth=valid.sum(1),error=a['error'][ix])


def descriptor(loc,delta):
    # Angle deviations are tolerated more on the longer reaches.
    scale=1.+.13*BACK[:delta.shape[-1]]
    v=delta/scale
    return np.column_stack((loc.real/5.,loc.imag/5.,v.real,v.imag))


class Atlas:
    def __init__(self,entries):
        check(bool(entries),'No training rows')
        data={k:np.concatenate([r[k] for r in entries]) for k in entries[0]}
        self.z=data['z']
        self.d=data['delta']
        self.err=data['error']
        self.index={}
        for floor in np.unique(data['floor']):
            for depth in DEPTH:
                ix=np.flatnonzero((data['floor']==floor)&(data['depth']>=depth))
                if not len(ix):
                    continue
                self.index[floor,depth]=(
                    self.build(ix,depth),self.build(ix,0))

    def build(self,ix,depth):
        desc=descriptor(self.z[ix],self.d[ix,:depth])
        # Repeated surveys should not crowd out a distinct corridor.
        cell=np.rint(desc*np.r_[5.,5.,np.full(2*depth,1.5)]).astype(int)
        _,unique=np.unique(cell,axis=0,return_index=True)
        return cKDTree(desc[unique]),ix[unique]

    def proposals(self,level,centres,delta,valid,old,orig,usable):
        """The second bank ignores shape. Its size is paired per query after search."""
        shape=(len(old),COUNT)
        out=np.broadcast_to(old[:,None],shape).copy()
        eligible=np.zeros(shape,bool)
        info=np.zeros(shape+(5,))
        near=out.copy()
        near_ok=eligible.copy()
        depth=np.zeros(len(old),int)
        for length in DEPTH:
            for floor in np.unique(level[np.isfinite(level)]):
                if (floor,length) in self.index:
                    depth[(level==floor)&valid[:,length-1]]=length
        for (floor,length),banks in self.index.items():
            row=np.flatnonzero((level==floor)&(depth==length))
            if not len(row):
                continue
            loc=centres[row].ravel()
            for j,(tree,idx) in enumerate(banks):
                width=length if j==0 else 0
                d=np.repeat(delta[row,:width],centres.shape[1],axis=0)
                desc=descriptor(loc,d)
                k=min(24,len(idx))
                cost,ix=tree.query(desc,k=list(range(1,k+1)))
                cost=cost.reshape(len(row),-1)
                ix=idx[ix].reshape(len(row),-1)
                cand=self.z[ix]
                # Do not count an existing option as a newly found position.
                dis=abs(cand-old[row,None])
                allowed=(dis>.25)&(dis<=25.)
                for col in range(orig.shape[1]):
                    allowed &= ~usable[row,col,None] | (abs(cand-orig[row,col,None])>.35)
                if j==0:
                    # Do not attach a crossing or opposing leg just for its proximity.
                    a=delta[row,1,None]
                    b=self.d[ix,1]
                    cosine=(a*b.conj()).real/np.maximum(.1,abs(a)*abs(b))
                    allowed &= (abs(a)>=1.5)&(abs(b)>=1.5)&(cosine>=.45)
                rr=np.arange(len(row))
                target,mask=(out,eligible) if j==0 else (near,near_ok)
                for col in range(COUNT):
                    best=np.argmin(np.where(allowed,cost,np.inf),axis=1)
                    found=allowed[rr,best]
                    dest=row[found]
                    q=ix[rr,best]
                    target[dest,col]=self.z[q[found]]
                    mask[dest,col]=True
                    if j==0:
                        diff=abs(self.d[q,:length]-delta[row,:length])
                        info[row,col,:]=np.column_stack((cost[rr,best],cosine[rr,best],
                                       self.err[q],np.mean(diff,axis=1),np.max(diff,axis=1)))
                    allowed &= abs(cand-self.z[q,None])>=2.5
        info[~eligible]=0.
        return out,eligible,info,near,near_ok,depth
