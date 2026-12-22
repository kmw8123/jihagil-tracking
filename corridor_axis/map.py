"""Soft parallel-walking evidence from undirected measured training segments."""
from functools import lru_cache
import numpy as np
from tracking.source import LOCAL
from tracking.train import xy
from heldout_sources.ipin2018 import read_local
from recovery.beam import raster
from heading_drift.train import geo

def measured(year):
    if year=='2018':
        for _,x in read_local('train'):yield x['POSI']
    elif year in ('2019','2020','2022','2025'):
        for path in sorted((LOCAL/year/'train').glob('train-*.npz')):
            with np.load(path,allow_pickle=False) as a:yield a['POSI']
    else:raise ValueError('Unregistered training site')

def segments(records,origin):
    unique=set()
    for y in records:
        q=xy(y,origin)
        for a,b,u,v in zip(q[:-1],q[1:],y[:-1,3],y[1:,3]):
            if u!=v or np.linalg.norm(a-b)<3.:continue
            p,r=sorted([tuple(a),tuple(b)])
            unique.add((u,p,r))
    return sorted(unique)

def field(g,lines):
    # Distance to each measured axis for every grid cell near its line segment.
    # Store tracks in 10-degree bins, modulo pi (no assumed direction of use).
    grid,origin=raster(g)
    dist=np.full((*grid.shape,18),np.inf,np.float32)
    for level,a,b in lines:
        j=int(np.searchsorted(g['levels'],level))
        u=complex(*a)-origin; v=complex(*b)-origin
        angle=int(np.rint(np.angle(v-u)*18/np.pi))%18
        x=slice(max(0,int(min(u.real,v.real))-7),min(grid.shape[1],int(max(u.real,v.real))+9))
        y=slice(max(0,int(min(u.imag,v.imag))-7),min(grid.shape[2],int(max(u.imag,v.imag))+9))
        px=np.arange(x.start,x.stop)[:,None]+1j*np.arange(y.start,y.stop)
        ratio=np.clip(((px-u)/(v-u)).real,0.,1.)
        error=abs(px-u-ratio*(v-u))
        view=dist[j,x,y,angle]
        np.minimum(view,error,out=view)
    near=dist.min(axis=-1)
    active=near<=6.
    start=np.zeros_like(near,dtype=np.int32)
    start[active]=np.arange(active.sum())+1
    angle=np.arange(18)*np.pi/18
    costs=dist[active]**2/9
    nearest=costs.min(axis=1)
    best=np.zeros((len(costs)+1,18),'i1')
    extra=np.zeros((len(costs)+1,18),'f')
    for k,theta in enumerate(angle):
        scores=costs+7.*np.sin(angle-theta)**2
        best[1:,k]=scores.argmin(axis=1)
        extra[1:,k]=np.maximum(0.,scores.min(axis=1)-nearest)
    return start,angle,best,extra

@lru_cache(maxsize=3)
def atlas(yr):
    g,_=geo(yr)
    return field(g,segments(measured(yr),g['origin']))

def parallel(atlas,j,x,y,hd):
    ids,angle,best,extra=atlas
    ix=ids[j,x,y]
    bins=np.rint(np.angle(hd)*18/np.pi).astype(int)%18
    th=angle[best[ix,bins]]
    orth=np.angle(np.exp(2j*th)*(hd.conj()**2))*.5
    return extra[ix,bins],np.where(ix>0,orth,0.)
