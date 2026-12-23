"""Displacement frame filter. Accumulates every surveyed floor before decoding."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix

CELL=2.5
SIDE=256
AGE=120
DRIFT=np.array([1.,.82,1.18,np.exp(.32j),np.exp(-.32j)])
MIX=np.array([.46,.14,.14,.13,.13],dtype=np.float32)


class Grid:
    def __init__(self,centres,prior):
        c=np.asarray(centres,float)
        pi=np.asarray(prior,float)
        if (c.ndim!=2 or c.shape[1]!=3 or not len(c) or pi.shape!=(len(c),)
                or not np.isfinite(c).all() or not np.isfinite(pi).all() or np.any(pi<0)
                or abs(pi.sum()-1.)>.0001):
            raise ValueError('Invalid survey')
        self.levels=np.unique(c[:,0])
        self.channels=len(c)
        cells=np.rint(c[:,1:]/CELL).astype(int)
        jump=np.mgrid[-1:2,-1:2].reshape(2,-1).T
        out=[]
        for j,f in enumerate(self.levels):
            pts=np.unique((cells[c[:,0]==f,None,:]+jump).reshape(-1,2),axis=0)
            if np.ptp(pts,axis=0).max()+np.ceil(1.5*AGE*1.18/CELL)+2>=SIDE:
                raise ValueError('Residual ring too small for this site')
            out.append(np.column_stack([np.full(len(pts),j),pts]))
        g=np.vstack(out)
        self.x,self.y=g[:,1],g[:,2]
        self.f=self.levels[g[:,0]]
        self.offset=g[:,0]*SIDE**2
        self.z=CELL*(self.x+1j*self.y)
        # A separate coordinate axis prevents any kernel from crossing a floor boundary.
        pts=np.c_[self.z.real,self.z.imag,g[:,0]*100.]
        neural=np.c_[c[:,1:],np.searchsorted(self.levels,c[:,0])*100.]
        self.tree=cKDTree(pts)
        def kernel(other,radius,fn):
            t=self.tree.sparse_distance_matrix(cKDTree(other),radius,output_type='coo_matrix')
            return csr_matrix((fn(t.data).astype('f'),(t.row,t.col)),shape=t.shape)
        self.encode=kernel(neural,10.,lambda d:np.exp(-.5*(d/2.7)**2))
        self.readout=kernel(pts,5.,lambda d:.6+.4*np.exp(-.5*(d/2.7)**2))
        self.visit=(self.encode@pi).astype('f')
        self.scale=np.clip((.025/(.004+self.visit))**.66,.25,4.).astype('f')
        self.near={level:np.flatnonzero(self.f==level) for level in self.levels}

    def encode_block(self,p):
        if (p.ndim!=2 or p.shape[1]!=self.channels or not np.isfinite(p).all() or
                (p<0).any() or not np.allclose(p.sum(1),1.,rtol=0.,atol=.0001)):
            raise ValueError('Expected one full posterior per tick')
        return (self.encode@p.T).T.astype('f',copy=False)


class Memory:
    """A state cell is addressed by location minus accumulated displacement, not by frame."""
    def __init__(self,grid,plain=False):
        self.grid=grid
        self.plain=plain
        self.rates=DRIFT[:1] if plain else DRIFT
        self.u=0j
        self.j=0
        self.elapsed=0.
        size=SIDE*SIDE*len(grid.levels)
        self.stride=np.arange(len(self.rates),dtype=np.int64)[:,None]*size
        n=len(self.rates)*size
        self.last=np.full(n,-AGE-1,np.int32)
        self.total=np.zeros(n,'f')
        self.decay=np.exp(-.5*np.arange(AGE+2)/17.).astype('f')

    def index(self):
        g=self.grid
        d=self.u*self.rates/CELL
        dx,dy=np.rint(d.real).astype(int),np.rint(d.imag).astype(int)
        # The spatial period exceeds the site extent plus the largest allowed live displacement.
        x=(g.x[None,:]-dx[:,None])&(SIDE-1)
        y=(g.y[None,:]-dy[:,None])&(SIDE-1)
        return self.stride+g.offset+x*SIDE+y

    def tick(self,evidence,v,fresh):
        if (not np.isfinite(v) or evidence.shape!=self.grid.z.shape or
               not np.isfinite(evidence).all() or np.any(evidence<0)):
            raise ValueError('Invalid field')
        self.u+=v*min(1.,1.5/max(abs(v),1.e-9))
        keys=self.index().ravel()
        age=self.j-self.last[keys]
        power=np.where(age<=AGE,self.decay[np.minimum(age,AGE+1)],0.)
        prev=(self.total[keys]*power).reshape(len(self.rates),-1)
        if self.plain:
            factor=.20
            value=np.log1p(40.*evidence)
        else:
            # Overlapping neural windows are not independent observations.
            factor=.025+.225*min(abs(v)/.65,1.)+.085*float(fresh)
            value=np.log1p(40.*evidence*self.grid.scale)
        if self.j==0:
            factor=1.
        field=prev+factor*value[None,:]
        self.total[keys]=field.ravel()
        self.last[keys]=self.j
        self.j+=1
        self.elapsed=self.elapsed*float(self.decay[1])+factor
        # Compare fixed heading/scale tracks before selecting a mode.
        logits=(field*(min(1.45,6./max(1.,self.elapsed)))).astype('f')
        likelihood=np.exp(logits-logits.max())
        if self.plain:
            return likelihood[0]
        return (likelihood*MIX[:,None]).sum(0)


def decode(grid,weights,evidence,level,base):
    score=grid.readout@weights
    top=int(score.argmax())
    global_floor=grid.f[top]
    ids=grid.near.get(level)
    if ids is None or not len(ids):
        return base,global_floor,np.zeros(14)
    k=ids[score[ids].argmax()]
    dist=abs(grid.z[ids]-grid.z[k])
    region=dist<=5.
    weight=weights[ids]
    local=weight[region]
    z=(grid.z[ids[region]]@local)/max(float(local.sum()),1.e-25)
    if local.sum()<=1.e-22:
        return base,global_floor,np.zeros(14)
    b=abs(grid.z[ids]-base)
    mass=float(weight.sum())
    peak=float(score[k])
    other=float(score[ids[dist>8.]].max(initial=0.))
    near=float(weight[b<=5.].sum())
    sharp=float(weight[dist<=2.6].sum())
    sig=evidence[ids]
    e0=float(sig[region].max(initial=0.))
    eb=float(sig[b<=5.].max(initial=0.))
    total=max(float(weights.sum()),1.e-22)
    stats=np.array([peak/mass,other/peak,near/mass,sharp/mass,mass/total,
                    peak/float(score[top]),float(level==global_floor),
                    e0,eb,float(sig.max()),float(grid.visit[k]),abs(z-base),
                    b.min(),float((local*abs(grid.z[ids[region]]-z)).sum()/local.sum())])
    return z,global_floor,stats


def replay(grid,p,base,v,fresh,plain=False):
    n=len(p)
    if (not n or base.shape!=(n,3) or v.shape!=(n,) or fresh.shape!=(n,)
            or not np.isfinite(v).all() or fresh.dtype!=bool):
        raise ValueError('Bad input series')
    good=np.isfinite(base).all(1)
    origin=np.where(good,base[:,0]+1j*base[:,1],0j)
    z=np.zeros(n,complex)
    f=np.zeros(n)
    x=np.zeros((n,14),'f')
    tracker=Memory(grid,plain)
    for j in range(0,n,192):
        block=grid.encode_block(p[j:j+192])
        for t,e in enumerate(block,j):
            w=tracker.tick(e,v[t],fresh[t])
            z[t],f[t],x[t]=decode(grid,w,e,base[t,2],origin[t])
    return dict(z=z,f=f,x=x)
