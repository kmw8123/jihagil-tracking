"""Causal forward filter on survey cells. This module does not read any track files."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from route_transfer.online import cap,dot


def unit(v):
    s=float(v.sum())
    if not np.isfinite(s) or s<=0.:
        raise ValueError('No valid probability')
    return v/s


class Layer:
    def __init__(self,net,level):
        nodes=net['points']
        ids=np.flatnonzero(nodes[:,0]==level)
        if not len(ids):
            raise ValueError('Missing floor')
        self.ids=ids
        self.z=nodes[ids,1]+1j*nodes[ids,2]
        self.tree=cKDTree(nodes[ids,1:])
        self.prior=unit(net['seen'][ids].astype(float)**.23)
        self.scale=np.clip((net['seen'][ids]/np.median(net['seen'][ids]))**(-.43),.32,3.5)
        n=len(ids)
        index=np.full(len(nodes),-1,np.int64)
        index[ids]=np.arange(n)
        a,b=index[net['links']].T
        use=a>=0
        left,right=a[use],b[use]
        if np.any(right<0):
            raise ValueError('Edge to a different floor')
        direct=csr_matrix((net['count'][use].astype(float),(left,right)),shape=(n,n))
        direct+=direct.T
        binary=direct.sign()
        two=binary@binary
        near=self.tree.sparse_distance_matrix(self.tree,4.6,output_type='coo_matrix')
        i,j,d=near.row,near.col,near.data
        self.disk=csr_matrix((.55+.45*np.exp(-.5*(d/2.7)**2),(i,j)),shape=(n,n))
        eligible=d<=3.5
        i,j=i[eligible],j[eligible]
        w=np.asarray(direct[i,j]).ravel()
        link2=np.asarray(two[i,j]).ravel()
        edge=np.where(i==j,.80,np.where(w>0.,1.+.38*np.log1p(w),np.where(link2>0.,.55,.115)))
        self.bank={}
        delta=self.z[j]-self.z[i]
        for key in range(16):
            v=np.exp(2j*np.pi*key/16.)*1.5
            kernel=np.exp(-.5*(abs(delta-v)/.91)**2)
            for trained,mult in ((False,1.),(True,edge)):
                prob=kernel*mult
                row=np.bincount(i,weights=prob,minlength=n)
                # Rows normalize movement. A separate likelihood scores heading compatibility.
                compat=np.clip(row/np.median(row),.22,1.)**(.42 if trained else 0.)
                self.bank[key,trained]=csr_matrix((prob*compat[i]/row[i],(j,i)),shape=(n,n))

    def advance(self,q,v,trained):
        key=int(np.rint(np.angle(v)*8./np.pi))%16
        return unit(self.bank[key,trained]@q)

    def decode(self,q,shift,point):
        mass=self.disk@q
        best=int(mass.argmax())
        dist=abs(self.z-self.z[best])
        pick=dist<=4.6
        z=complex(q[pick]@self.z[pick]/max(1.e-20,q[pick].sum()))+shift
        peak=mass[best]
        other=mass[dist>8.].max(initial=0.)
        local=q[abs(self.z+shift-point)<=5.].sum()
        return z,peak,other/peak,local


class Map:
    def __init__(self,data,net):
        nodes=data['points']
        links,counts,seen=data['links'],data['count'],data['seen']
        if (nodes.ndim!=2 or nodes.shape[1]!=3 or not len(nodes) or not np.isfinite(nodes).all()
                or not np.array_equal(nodes,net['points']) or seen.shape!=(len(nodes),)
                or not np.isfinite(seen).all() or (seen<=0).any()
                or links.ndim!=2 or links.shape[1]!=2 or links.dtype.kind not in ('u','i')
                or (links<0).any() or (links>=len(nodes)).any() or (links[:,0]>=links[:,1]).any()
                or counts.shape!=(len(links),) or not np.isfinite(counts).all() or (counts<=0).any()
                or len(np.unique(links,axis=0))!=len(links)
                or np.any(counts>seen[links].min(axis=1))
                or not np.array_equal(nodes[links[:,0],0],nodes[links[:,1],0])
                or net['centres'].ndim!=2 or net['centres'].shape[1]!=3
                or not len(net['centres']) or not np.isfinite(net['centres']).all()):
            raise ValueError('Invalid graph')
        self.layers={s:Layer(data,s) for s in np.unique(nodes[:,0])}
        centres=net['centres']
        cloud=cKDTree(np.c_[nodes[:,0]*100.,nodes[:,1:]])
        codes=cKDTree(np.c_[centres[:,0]*100.,centres[:,1:]])
        hit=cloud.sparse_distance_matrix(codes,9.,output_type='coo_matrix')
        same=nodes[hit.row,0]==centres[hit.col,0]
        self.proj=csr_matrix((np.exp(-.5*(hit.data[same]/2.25)**2),(hit.row[same],hit.col[same])),
                             shape=(len(nodes),len(centres)))

    def encode(self,p):
        if (p.ndim!=2 or p.shape[1]!=self.proj.shape[1] or (p<0).any() or
                not np.allclose(p.sum(1),1.,rtol=0.,atol=.0001)):
            raise ValueError('Expected a neural probability distribution')
        return (self.proj@p.T).T


class Chain:
    def __init__(self,building,trained):
        self.building=building
        self.trained=trained
        self.layer=None
        self.q=None
        self.shift=0j
        self.age=0

    def tick(self,base,v,ev,fresh):
        level=base[2]
        layer=self.building.layers.get(level)
        if not np.isfinite(base).all() or layer is None:
            self.layer=self.q=None
            self.shift=0j
            return complex(*base[:2]),np.zeros(6)
        point=complex(*base[:2])
        distance=min(1.5,abs(v))
        if self.layer is not layer:
            self.layer=layer
            self.age=0
            self.shift=0j
            self.q=unit(layer.prior*(.08+np.exp(-.5*(abs(layer.z-point)/4.)**2)))
        else:
            self.shift+=cap(v,1.5)
            if abs(self.shift)>=1.5:
                self.q=layer.advance(self.q,self.shift,self.trained)
                self.shift-=cap(self.shift,1.5)
        # Keep a low probability of re-entry on a disconnected or poorly surveyed branch.
        resets=.0006+.005*distance+.003*fresh
        self.q=(1.-resets)*self.q+resets*layer.prior
        obs=ev[layer.ids]
        strength=.025+.38*min(1.,distance/.7)+.31*fresh
        self.q=unit(self.q*(1.+72.*obs*layer.scale)**strength)
        self.age+=1
        z,p,r,local=layer.decode(self.q,self.shift,point)
        e=float(obs[abs(layer.z-z)<=5.].max(initial=0.))
        return z,np.array([p,r,local,e,float(obs.max()),abs(z-point)])


class Screen:
    def __init__(self):
        self.shown=self.level=None
        self.offset=self.velocity=0j
        self.gap=0

    def tick(self,base,v,z,x):
        self.gap+=1
        if not np.isfinite(base).all() or self.level!=base[2]:
            self.offset=self.velocity=0j
            self.level=base[2]
        if not np.isfinite(base).all():
            return None
        point=complex(*base[:2])
        if self.shown is None:
            self.shown=point
            self.gap=0
            return point
        p,other,local,e,top,gap=x
        ready=p>.38 and other<.46 and e>.024 and e>.21*top
        if gap>12:
            ready=ready and p>.52 and other<.23 and e>.62*top
        if ready:
            fraction=.3 if gap<4. else (.73 if local<.22 else .48)
            correction=cap(z-point,36.)*fraction
        else:
            correction=0j
        self.offset+=cap(.30*(correction-self.offset),.85)
        if not correction and abs(self.offset)<.01:
            self.offset=0j
        d=point+self.offset-self.shown
        if self.offset and dot(self.velocity,d)<-.35*abs(self.velocity)*abs(d) and (
                abs(v)<.12 or dot(v,d)<.45*abs(v)*abs(d)):
            d=.22*d+.28*self.velocity+.28*v
        self.velocity=cap(d,1.5*self.gap)
        self.shown+=self.velocity
        self.gap=0
        return self.shown


def replay(building,p,base,v,fresh):
    n=len(base)
    if (base.shape!=(n,3) or n<1 or v.shape!=(n,) or not np.isfinite(v).all() or len(p)!=n
            or fresh.shape!=(n,) or fresh.dtype!=bool or np.any(np.isinf(base))
            or np.any(np.isfinite(base).any(1)!=np.isfinite(base).all(1))):
        raise ValueError('Invalid observation stream')
    curves={k:base.astype(float,copy=True) for k in ('near','graph','raw_near','raw_graph')}
    stats={k:np.zeros((n,6)) for k in ('near','graph')}
    pairs=[(name,Chain(building,flag),Screen()) for name,flag in [('near',False),('graph',True)]]
    for j in range(0,n,180):
        for i,ev in enumerate(building.encode(p[j:j+180]),j):
            for key,chain,screen in pairs:
                z,x=chain.tick(base[i],v[i],ev,bool(fresh[i]))
                stats[key][i]=x
                y=screen.tick(base[i],v[i],z,x)
                if y is not None:
                    curves[key][i,:2]=y.real,y.imag
                    curves['raw_'+key][i,:2]=z.real,z.imag
    return curves,stats
