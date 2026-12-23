"""Estimate local support from the history ending at each issued screen tick."""
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix
from route_transfer.online import cap
from station_radius import network
from .learn import features


def local(net,p,levels):
    # Each centre is a centroid of training cells, on a single training floor.
    centres=net['centres']
    z=centres[:,1]+1j*centres[:,2]
    d=network.distances(centres,centres)
    kernel=.65*(d<=5.)+.35*np.exp(-.5*(d/2.8)**2)
    kernel[kernel<.0001]=0.
    support=csr_matrix(kernel)@p.T
    where=np.full(len(p),complex(np.nan,np.nan))
    weight=np.zeros(len(p))
    for floor in np.unique(levels):
        columns=np.flatnonzero(levels==floor)
        rows=np.flatnonzero(centres[:,0]==floor)
        if not len(rows):
            continue
        indices=rows[np.argmax(support[np.ix_(rows,columns)],axis=0)]
        for k in np.unique(indices):
            ix=columns[indices==k]
            w=p[ix]*kernel[k]**3
            denom=w.sum(1)
            ok=denom>1.e-12
            where[ix[ok]]=(w[ok]@z)/denom[ok]
            weight[ix[ok]]=support[k,ix[ok]]
    return where,weight


class Display:
    def __init__(self,strong):
        self.strong=strong
        self.history=deque(maxlen=10)
        self.last=None
        self.level=None
        self.motion=0j
        self.offset=0j
        self.count=0

    def tick(self,x,floor,step,point,q):
        if (not np.isfinite([x,step,floor,q]).all() or not 0.<=q<=1.00001 or
                (q>0. and not np.isfinite(point))):
            raise ValueError('Invalid update')
        first=self.last is None
        if self.level!=floor:
            self.level=floor
            self.motion=self.offset=0j
            self.history.clear()
        self.motion+=step
        self.history.append((point-self.motion,q))
        goal=0j
        if not first and q>=(.18 if self.strong else .36):
            total=0.
            centre=0j
            count=0
            for j,(p,r) in enumerate(reversed(self.history)):
                if r<=.1:
                    continue
                dist=abs(p+self.motion-point)
                if dist>4.:
                    continue
                w=r*r*.89**j/(1.+(dist/3.)**2)
                centre+=w*p
                total+=w
                count+=1
            if count>=3:
                delta=centre/total+self.motion-x
                if self.strong or abs(delta)<=12.:
                    blend=(.8 if self.strong else .48)*min(1.,q/.7)
                    goal=cap(delta,18. if self.strong else 5.)*blend
                    self.count+=1
        self.offset+=cap(.34*(goal-self.offset),.68)
        self.last=x if first else self.last+cap(x+self.offset-self.last,1.5)
        return self.last


def infer(net,mode,w,path,v,keys):
    floor=path[:,2]
    x=features(w,v,floor,keys,mode)
    p=network.forward(x,net)[-1]
    z,q=local(net,p,floor)
    raw=path.copy()
    raw[:,0],raw[:,1]=z.real,z.imag
    result={'prior':path,'raw':raw}
    counts={}
    for kind in ('guarded','strong'):
        out=path.copy()
        display=Display(kind=='strong')
        for j,(px,py,f) in enumerate(path):
            r=display.tick(complex(px,py),f,v[j],z[j],q[j])
            out[j,:2]=r.real,r.imag
        counts[kind]=display.count
        result[kind]=out
    return result,counts
