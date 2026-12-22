"""2D map alignment with unknown initial heading. No later waypoint or destination given."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt
from indoor_geometry import load_grid
from .train import speed

@lru_cache(maxsize=20)
def field(site,floor):
    mask,orig=load_grid(site,floor)
    if not mask.any():raise ValueError('Blank geometry')
    return .5*distance_transform_edt(~mask),complex(*orig)

def candidates(o,anchor,site,floor,net):
    dist,origin=field(site,floor)
    valid=o['valid']
    speed0=np.where(valid,speed(o['X'],net),0)
    turn=np.cumsum(o['turn'])-.5*o['turn']
    offset=np.cumsum(.5*speed0*np.exp(1j*turn))
    # Bearings are initially uniform. No training-site transform or initial heading is supplied.
    rotations=np.exp(2j*np.pi*np.arange(72)/72)
    stride=np.array([.91,1.,1.09])
    rot=(stride[:,None]*rotations).ravel()
    prior=np.repeat(-.5*((stride-1)/.07)**2,72)
    P=complex(*anchor)+np.outer(offset,rot)
    pix=(P-origin)*2
    x=np.rint(pix.real).astype(int);y=np.rint(pix.imag).astype(int)
    gx=x.clip(0,dist.shape[0]-1);gy=y.clip(0,dist.shape[1]-1)
    gap=dist[gx,gy]+.5*np.hypot(x-gx,y-gy)
    # A missing corridor can be a map error. No absolute wall rejection.
    cost=np.minimum(2.5,np.log1p((gap/1.35)**2))*np.minimum(1,speed0)[:,None]
    support=np.cumsum(cost,axis=0)
    W=prior-.65*support
    W=np.exp(W-W.max(1,keepdims=True))
    W/=W.sum(1,keepdims=True)
    center=W@rot
    # Point estimate for ambiguous corridors, and mode of the densest +/-20 degree sector.
    density=W.reshape(len(W),3,72).sum(1)
    near=sum(np.roll(density,i,axis=1) for i in range(-4,5))
    top=near.argmax(1)
    local=W*(np.cos(np.angle(rot[None,:]*rotations[top,None].conj()))>=np.cos(np.deg2rad(25)))
    guess=(local@rot)/np.maximum(1.e-10,local.sum(1))
    vote=np.where(abs(center)>.45,guess,center)
    return {k:complex(*anchor)+offset*ratio for k,ratio in [('mean',center),('mode',guess),('mixture',vote)]}

def run(o,meta,net):
    t=o['t'];y=o['y']
    target=y[1:,1]+1j*y[1:,2]
    hold=abs(target-(y[0,1]+1j*y[0,2]))
    errs=dict(hold=hold)
    if not len(t):
        for key in ('mean','mode','mixture'):errs[key]=np.full(len(target),np.inf)
        return errs
    pred=candidates(o,y[0,1:],meta['site'],meta['floor'],net)
    ix=np.searchsorted(t,y[1:,0],side='right')-1
    good=(ix>=0)&(y[1:,0]-t[ix]<=.501)&o['valid'][ix]
    for k,p in pred.items():
        errs[k]=np.where(good,abs(target-p[ix]),np.inf)
    return errs
