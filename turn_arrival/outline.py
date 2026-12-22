"""Fit local coordinate frames from the supplied calibration rasters. Training points only."""
import csv
import io
import itertools
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from tracking.source import SOURCES
from tracking.train import xy
from .storage import hashfile,SITE


def register(geo,spots):
    if geo.shape!=(6,2) or spots.shape!=(6,2) or not np.isfinite(geo+spots).all():
        raise ValueError('Six calibration IDs required')
    g=np.c_[geo,np.ones(len(geo))]
    # The correct permutation preserves all point-pair distance ratios.
    dist=np.linalg.norm(geo[:,None]-geo[None,:],axis=2)
    points=spots[np.array(list(itertools.permutations(range(6))))]
    pair=np.linalg.norm(points[:,:,None]-points[:,None],axis=-1)
    scale=np.linalg.norm(pair[0])/np.linalg.norm(dist)
    k=np.square(pair-scale*dist).sum((1,2)).argmin()
    transform=np.linalg.lstsq(g,points[k],rcond=None)[0]
    delta=np.linalg.norm(g@transform-points[k],axis=1)
    if delta.max()>.75 or np.linalg.cond(transform[:2])>1.02:
        raise ValueError('Poor map registration')
    return transform,float(scale),float(delta.max())


def raster(blob):
    a=np.asarray(Image.open(io.BytesIO(blob)).convert('RGBA'))
    tint=(a[:,:,3]>0)&(np.ptp(a[:,:,:3],axis=2)>30)
    boxes=ndimage.find_objects(ndimage.label(tint)[0])
    spots=np.array([[(p.start+p.stop)*.5 for p in box[::-1]] for box in boxes])
    labels,_=ndimage.label((a[:,:,3]>100)&(a[:,:,0]<150))
    y,x=np.where(labels==np.bincount(labels.ravel())[1:].argmax()+1)
    return spots,np.array([x.min(),y.min(),x.max(),y.max()])


@dataclass(frozen=True)
class Outline:
    transform:np.ndarray
    bounds:np.ndarray
    scale:float

    def outside(self,z):
        q=np.stack((z.real,z.imag),axis=-1)@self.transform[:2]+self.transform[2]
        return np.maximum(self.bounds[:2]-q,q-self.bounds[2:]).max(-1)/self.scale


def plan(origin):
    p=Path(os.environ['JIHAGIL_ARCHIVE'])
    checksum=hashfile(p)
    if checksum!=SOURCES[SITE][1]:
        raise ValueError('Calibrated 2022 source archive required')
    with zipfile.ZipFile(p) as z:
        names=[s for s in z.namelist() if '/02 Supplementary Files/' in s]
        label,=[s for s in names if s.endswith('/calibration_points.csv')]
        rows=list(csv.reader(z.read(label).decode('utf8').splitlines()))
        if rows[0]!=['X_Longitude','Y_Latitude','PointID']:
            raise ValueError('Unknown axis order')
        geo=xy(np.asarray(rows[1:],float)[:,[2,1,0]],origin)
        maps=sorted(s for s in names if '/01 - Calibration Floormaps/' in s and s.endswith('.png'))
        if len(maps)!=3:
            raise ValueError('Incomplete plans')
        ref,boxes=zip(*(raster(z.read(s)) for s in maps))
        if any(not np.array_equal(d,ref[0]) for d in ref):
            raise ValueError('Inconsistent floors')
        tr,scale,error=register(geo,ref[0])
        rect=np.r_[np.min(boxes,axis=0)[:2],np.max(boxes,axis=0)[2:]]
    return Outline(tr,rect,scale),dict(archive=checksum,plans=len(maps),
        calibration_points=len(geo),max_error_pixel=round(error,4),pixels_per_m=round(scale,4))


def landmarks(plan,marks,origin):
    sites={}
    for i,y in enumerate(marks):
        a=xy(y,origin)
        for z,f in zip(a[:,0]+1j*a[:,1],y[:,3],strict=True):
            if plan.outside(z)>2.:
                sites.setdefault((z,f),set()).add(i)
    chosen=[k for k,u in sites.items() if len(u)>=2]
    if not chosen:
        raise ValueError('No outside measurements')
    z,levels=zip(*chosen)
    return np.array(z),np.array(levels)
