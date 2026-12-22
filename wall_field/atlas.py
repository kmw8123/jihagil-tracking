"""Local distance fields. Keep raster geometry independent of the display and its labels."""
import io
import os
import zipfile
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.ndimage import label,distance_transform_edt
from geometry import blueprint2020 as lib
from tracking.train import xy
from tracking.source import LOCAL
from corridor_bank.crossfit import split_indices
from turn_arrival.outline import plan
from . import control as c

YEARS=('2018','2019','2020','2022')
HASH20='d8d15b51e440eb53b86e575fa809bd8acde7521cee4af77851201dfe9e714411'


def rasters(year,origin):
    if year in ('2018','2019'):
        from .legacy import rasters as legacy
        return legacy(year,origin)
    out={}
    if year=='2022':
        outline,_=plan(origin)
        with zipfile.ZipFile(os.environ['JIHAGIL_ARCHIVE']) as z:
            for f in range(3):
                key,=[s for s in z.namelist() if '/02 Supplementary Files/01 - Calibration Floormaps/' in s
                       and s.endswith(f'UMINHO_B11_EE_Floor0{f}_B.png')]
                a=np.asarray(Image.open(io.BytesIO(z.read(key))).convert('RGBA'))
                blank=(a[:,:,0]>200)|(a[:,:,3]<100)
                regions=label(blank)[0]
                out[f]=outline.transform,blank&(regions!=regions[0,0])
    elif year=='2020':
        p=LOCAL/'2020_IPIN_Competition_Track03.zip'
        if c.hashfile(p)!=HASH20:
            raise ValueError('Changed map archive')
        with zipfile.ZipFile(p) as z:
            rows=np.genfromtxt(io.BytesIO(lib._read(z,lib.CSV)),delimiter=',',skip_header=1)
            target=lib._xy(rows[rows[:,0].argsort()],origin)
            for f in lib.FLOORS:
                with Image.open(io.BytesIO(lib._read(z,lib.FILES[f]))) as im:
                    a=np.asarray(im)
                    fit,_=lib._registration(lib._controls(a),target)
                    out[f]=(np.linalg.inv(np.c_[fit,[0,0,1]])[:,:2],lib._mask(im,a))
    return out


def pixel(frame,x):
    return np.rint(np.stack([x.real,x.imag],axis=-1)@frame[:2]+frame[2]).astype(np.int64)


def hits(labelled,frame,z):
    uv=pixel(frame,z)
    valid=((uv>=0)&(uv<labelled.shape[::-1])).all(-1)
    a=np.zeros(len(z),labelled.dtype)
    u,v=uv[valid].T
    a[valid]=labelled[v,u]
    return a


def nearest(mask,frame):
    if not mask.any():
        return None
    iy,ix=distance_transform_edt(~mask,return_distances=False,return_indices=True)
    inv=np.linalg.inv(frame[:2])
    u=ix.astype(float)-frame[2,0]
    v=iy.astype(float)-frame[2,1]
    return (u*complex(*inv[0])+v*complex(*inv[1])).astype('c8')


@dataclass
class Layer:
    frame: np.ndarray
    raw: np.ndarray
    supported: np.ndarray
    component: np.ndarray

    def at(self,z):
        p=pixel(self.frame,z)
        ok=((p>=0)&(p<self.raw.shape[::-1])).all(-1)
        u,v=np.where(ok[...,None],p,0).reshape(-1,2).T
        idx=v.reshape(z.shape),u.reshape(z.shape)
        return (np.where(ok,self.raw[idx],z),np.where(ok,self.supported[idx],z),
                np.where(ok,self.component[idx],0),ok)


def layers(frame,mask,points,folds):
    # Compute connectivity at full resolution, then sample the IDs at ~20 cm.
    if mask.dtype!=bool or mask.ndim!=2 or frame.shape!=(3,2) or not np.isfinite(frame).all():
        raise ValueError('Invalid drawing')
    scale=np.sqrt(abs(np.linalg.det(frame[:2])))
    step=max(1,int(round(.2*scale)))
    full=label(mask)[0]
    tags=[hits(full,frame,z) for z in points]
    comp=full[::step,::step].copy()
    del full
    frame=frame/step
    raw=nearest(comp!=0,frame)
    if raw is None:
        raise ValueError('Empty plan')
    for fold,ref in folds:
        ids=np.unique(np.concatenate([tags[i] for i in ref]))
        selected=ids[ids!=0]
        sub=np.isin(comp,selected)
        supported=nearest(sub,frame)
        if supported is None:
            supported=raw
        yield fold,Layer(frame,raw,supported,comp),dict(components=int(len(np.unique(comp))-1),
             supported=int(len(selected)),grid_m=round(step/scale,4),
             samples=int((comp!=0).sum()),kept=int(sub.sum()))


def version():
    return {k:c.hashfile(c.HERE/(k+'.py')) for k in ('control','atlas','legacy')}|dict(
        blueprint=c.hashfile(Path(lib.__file__)),outline=c.hashfile(c.HERE.parent/'turn_arrival'/'outline.py'))


def name(year,fold,f):
    return c.OUT/f'atlas-{year}-{fold}-{f}.npz'


def build(year,ctrl):
    marks=list(c.train_fixes(year))
    sets=[(s,a) for s,a,_ in split_indices(marks)]+[(4,np.arange(len(marks)))]
    org=c.inputs((year,'train',0),ctrl['files'])['origin']
    files={}
    log={s:{} for s,_ in sets}
    for level,(frame,base) in rasters(year,org).items():
        a=[xy(y[y[:,3]==level],org) for y in marks]
        points=[z[:,0]+1j*z[:,1] for z in a]
        for s,m,stats in layers(frame,base,points,sets):
            p=name(year,s,level)
            np.savez_compressed(p,**vars(m))
            files[p.name]=c.hashfile(p)
            log[s][level]=stats
        print(year,level,log[4][level],flush=True)
    return log,files


def load(year,fold,meta):
    if year not in YEARS:
        return {}
    return {int(f):Layer(**c.verified(name(year,fold,f),meta['files']))
            for f in meta['survey'][year][str(fold)]}


def main():
    ctrl=c.load('control')
    if ctrl['source']!=c.source():
        raise ValueError('Replay changed')
    info=dict(source=version(),survey={},files={})
    for year in reversed(YEARS):
        log,files=build(year,ctrl)
        info['files'].update(files)
        info['survey'][year]=log
    if version()!=info['source']:
        raise ValueError('Drawing source changed')
    c.save('atlas',info)


if __name__=='__main__':
    main()
