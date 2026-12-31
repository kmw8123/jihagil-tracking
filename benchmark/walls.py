"""Exact horizontal slab intersections using the rendered station outline rails."""
from .stations import ROOT
import numpy as np
import json
from scipy.spatial import cKDTree

def border(site):
    root=ROOT/site
    layers=json.loads((root/'outline.json').read_text('utf-8'))
    for k,t in layers.items():
        f=0 if k=='G' else 2 if k=='2F' else -int(k[1:])
        for shape in t['outline']:
            for ring in shape:
                for p,q in zip(ring,ring[1:]+ring[:1]):
                    a,b=complex(*p),complex(*q)
                    if abs(b-a)>=.22:
                        yield f,(a+b)/2,(b-a)/abs(b-a),abs(b-a)/2+.02,.07

def hits(xy,floor,e,walls):
    hit=np.zeros(len(e),bool)
    for f in np.unique(floor):
        indices=np.flatnonzero(floor[e[:,0]]==f)
        a,b=xy[e[indices,0]],xy[e[indices,1]]
        c=(a+b)/2
        tree=cKDTree(np.c_[c.real,c.imag])
        for level,center,axis,l,d in walls:
            if level!=f:continue
            # Query along long walls in sections. Worst case graph half-edge is .435 m.
            n=max(1,int(np.ceil(l/2)))
            samples=center+axis*(2*l*(np.arange(n)+.5)/n-l)
            rad=np.hypot(l/n,d)+.436
            r=np.unique(np.array(sum(tree.query_ball_point(np.c_[samples.real,samples.imag],rad).tolist(),[]),dtype=int))
            if len(r)==0:continue
            p=(a[r]-center)/axis
            v=(b[r]-a[r])/axis
            lo=np.zeros(len(r));hi=np.ones(len(r))
            for x,dx,limit in [(p.real,v.real,l),(p.imag,v.imag,d)]:
                parallel=abs(dx)<1e-10
                stop=parallel&(abs(x)>limit)
                inv=np.divide(1.,dx,out=np.ones(len(r)),where=~parallel)
                p0=(-limit-x)*inv;p1=(limit-x)*inv
                lo=np.maximum(lo,np.where(parallel,0.,np.minimum(p0,p1)))
                hi=np.minimum(hi,np.where(parallel,1.,np.maximum(p0,p1)))
                hi[stop]=-1.
            hit[indices[r[lo<=hi]]]=True
    return hit
def rails(m):
    for x,z,f,u,v,ff,kind,p in m['links']:
        if kind!=1 or int(p):continue
        a,b=complex(x,z),complex(u,v)
        ax=(b-a)/abs(b-a)
        mid=(a+b)/2
        for side in [-1,1]:
            # InterchangeScene.tsx draws horizontal fare fences past outer cabinet.
            yield int(f),mid+1j*ax*side*(1.5*1.43+.91),1j*ax,.915,.0425
            for scale in [.5,1.5]:
                yield int(f),mid+1j*ax*side*scale*1.43,ax,.84,.225

def mask(site,m,ids,e):
    if site=='gangnam':return np.zeros(len(e),bool)
    p=m['points'][ids]
    return hits(p[:,0]+1j*p[:,1],p[:,2].astype(int),e,[*border(site),*rails(m)])
