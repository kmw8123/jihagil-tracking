"""Recover one similarity per station-line. Validate without refitting other levels."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree, ConvexHull, QhullError

def xy(value):
    data=np.asarray(value,dtype=float)
    if data.ndim!=2 or data.shape[1]!=2 or not np.isfinite(data).all():
        raise ValueError('expected finite horizontal vertex pairs')
    return np.unique(np.round(data,4),axis=0)

@dataclass
class Pose:
    # Row-vector east and *south* to local X and Z. No height or floor inference.
    matrix: np.ndarray
    offset: np.ndarray

    @property
    def scale(self):
        return float(np.linalg.norm(self.matrix[0]))

    def forward(self,p):
        return p@self.matrix+self.offset

    def inverse(self,q):
        return (q-self.offset)@np.linalg.inv(self.matrix)

def rectangle(rows):
    # Exhaust the edge bearings of the convex hull. Long side gives two
    # possible headings. Test all four to allow nearly square envelopes.
    hull=rows[ConvexHull(rows).vertices]
    edges=np.roll(hull,-1,axis=0)-hull
    best=None
    for dx,dz in edges:
        matrix=np.array([[dx,-dz],[dz,dx]])/np.hypot(dx,dz)
        tmp=hull@matrix
        lo,hi=tmp.min(axis=0),tmp.max(axis=0)
        dims=hi-lo
        if best is None or np.prod(dims)<best[0]:
            center=(lo+hi)*.5
            corners=np.array([lo,[lo[0],hi[1]],hi,[hi[0],lo[1]]])@matrix.T
            best=(np.prod(dims),corners)
    return best[1]

def fit(p,q):
    a=p-p.mean(0)
    b=q-q.mean(0)
    # Complex least squares restricts the transform to an isotropic scale
    # and a proper rotation, excluding mirrors, shear and axis distortion.
    denom=(a*a).sum()
    if denom<1e-8:raise ValueError('zero extent')
    c=(a*b).sum()/denom
    s=(a[:,0]@b[:,1]-a[:,1]@b[:,0])/denom
    mat=np.array([[c,s],[-s,c]])
    return Pose(mat,q.mean(0)-p.mean(0)@mat)

def match(p,q):
    p,q=xy(p),xy(q)
    if min(len(p),len(q))<30:return None
    try:
        a,b=rectangle(p),rectangle(q)
    except QhullError:
        return None
    tree=cKDTree(q)
    seeds=[fit(a,np.roll(b,k,axis=0)) for k in range(4)]
    seeds=[x for x in seeds if .1<x.scale<100]
    if not seeds:return None
    def cost(x,pts):
        d=tree.query(x.forward(pts))[0]/x.scale
        return float(np.minimum(d,1.).mean())
    check=p[::max(len(p)//800,1)]
    best=min(seeds,key=lambda s:cost(s,check))
    if cost(best,check)>.7:return None
    for radius in (.6,.22,.08,.03,.012):
        for _ in range(12):
            d,j=tree.query(best.forward(p))
            keep=d<=best.scale*radius
            if keep.sum()<30:break
            pose=fit(p[keep],q[j[keep]])
            delta=np.max(np.abs(best.forward(a)-pose.forward(a)))/best.scale
            if abs(pose.scale/best.scale-1)>.03:break
            best=pose
            if delta<.00001:break
    return best

def score(p,q,pose):
    p,q=xy(p),xy(q)
    if pose is None or len(p)==0 or len(q)==0:
        return {'vertices':len(p),'matched':0,'supported':False}
    tree=cKDTree(q)
    d,k=tree.query(pose.forward(p))
    d=d/pose.scale
    near=d<=.05
    n=int(near.sum())
    span=np.ptp(p,axis=0)
    covered=np.ptp(p[near],axis=0)/np.maximum(span,1e-8) if n else np.zeros(2)
    # Many nearly coincident SHP points can refer to a single GLB vertex.
    # A small patch, line or low-count drawing is insufficient.
    distinct=len(np.unique(k[near]))
    valid=bool(n>=.9*len(p) and distinct>=30 and span.min()>2 and covered.min()>=.8)
    return dict(vertices=len(p),matched=n,distinct=distinct,median=round(float(np.median(d)),5),
                p90=round(float(np.quantile(d,.9)),5),supported=valid)

def station(layers):
    # Select the most detailed floor by SHP vertex count, before measuring
    # alignment. No other floor participates in seed choice or refinement.
    if not layers:raise ValueError('no corresponding layers')
    base=max(sorted(layers),key=lambda lv:len(layers[lv][0]))
    pose=match(*layers[base])
    checks={str(l):score(*pair,pose) for l,pair in sorted(layers.items())}
    ok=checks[str(base)]['supported'] and any(c['supported'] for l,c in checks.items() if int(l)!=base)
    return dict(base=int(base),checks=checks,cross_floor=ok),pose
